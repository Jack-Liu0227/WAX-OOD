"""Unified representation-aware elastic-modulus analysis workflow."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

from severity_map.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    build_manifest,
    sha256_file,
    validate_manifest,
)
from severity_map.composition_characterization import (
    assess_directional_concentration,
    characterize_composition_groups,
    element_composition_contrast,
    element_enrichment_vs_complement,
)
from severity_map.distances import WSettings, split_distances
from severity_map.diversity_reference import (
    database_null_diversity,
    exclusive_composition_contrasts,
    overlap_aware_structural_contrasts,
    overlap_memberships,
    tail_membership,
    tail_sensitivity_membership,
)
from severity_map.feature_audit import export_feature_audit
from severity_map.model_partitioning import (
    ModelPartitionDestination,
    load_partitioned_model_evaluation,
    partition_model_evaluation,
)
from severity_map.representation_model_evaluation import (
    EvaluationFold,
    ModelEvaluationResult,
    NestedEvaluationSettings,
    build_performance_correlation_table,
    evaluate_nested_model_folds,
    paired_prediction_statistics,
    validate_paired_predictions,
)
from severity_map.representation_plotting import (
    ALL_METHODS,
    CORE_METHODS,
    plot_chemical_system_comparison,
    plot_diversity_vs_database,
    plot_element_frequency_comparison,
    plot_fold_profile,
    plot_loco_representation_distribution,
    plot_matbench_loco_profile,
    plot_paired_metric_differences,
    plot_performance_vs_extrapolation,
    plot_representation_extra_comparison,
)
from severity_map.representation_profiles import (
    RepresentationProfileSpec,
    compose_representation_profile,
    validate_profile_pair,
)
from severity_map.splits import SeveritySplit, discover_splits, load_frames

from .config import AnalysisConfig, ProfileConfig, TaskConfig
from .migration import (
    RelocationResult,
    commit_legacy_archive,
    materialize_relocated_tree,
    publish_composition_split_stage,
    tree_inventory,
    validate_relocated_json_paths,
)

_PROFILE_REPRESENTATIONS = {
    "composition": "composition_fraction_v1",
    "ofm": "ofm",
}
_FORBIDDEN_FIGURES = {".pdf", ".svg", ".tif", ".tiff", ".eps"}
_TAIL_W_SETTINGS = WSettings(
    p=1.0,
    q=2.0,
    solver="exact",
    scaler="standard",
    fit_scope="train",
    y_fit_scope="train",
    variance_floor_abs=0.0,
    variance_floor_rel=1e-8,
    attribution_mode="coupling_conditioned",
    max_dense_bytes=1 << 30,
    max_iter=1_000_000,
)


def _profile_spec(config: AnalysisConfig, profile: ProfileConfig) -> RepresentationProfileSpec:
    return RepresentationProfileSpec(
        profile_id=profile.profile_id,
        task_representations=profile.task_representations,
        task_order=config.task_order,
    )


def _fold_labels(task_index: int, method: str, paired: bool) -> tuple[str, ...]:
    if method == "RandCV":
        return tuple(f"fold_{index}" for index in range(5))
    if method == "LOCO":
        count = 50 if paired else 5
        return tuple(f"fold_{index}" for index in range(count))
    return ("single",)


def _synthetic_distances(config: AnalysisConfig) -> pd.DataFrame:
    """Create a full 240-environment/profile smoke fixture."""

    rows: list[dict[str, Any]] = []
    representations: dict[str, set[str]] = {task: set() for task in config.task_order}
    for profile in config.profiles:
        for task, representation in profile.task_representations.items():
            representations[task].add(representation)
    for task_index, task in enumerate(config.task_order):
        paired = task in config.paired_tasks
        for representation_index, representation in enumerate(sorted(representations[task])):
            scale = 1.0 + task_index / 12 + representation_index / 8
            for method_index, method in enumerate(ALL_METHODS):
                for fold_index, fold in enumerate(_fold_labels(task_index, method, paired)):
                    method_multiplier = 1.0 + method_index * 0.55
                    fold_multiplier = 1.0 + fold_index / (35 if method == "LOCO" else 25)
                    for space, base in (("X-space", 0.7), ("Y-space", 0.9)):
                        rows.append(
                            {
                                "task_key": task.lower().replace(" ", "_"),
                                "task_id": task,
                                "alloy": "Synthetic",
                                "dataset": "unrelated_smoke",
                                "target": "response",
                                "strategy": method,
                                "method_short": method,
                                "fold": fold,
                                "space": space,
                                "split_w": scale * base * method_multiplier * fold_multiplier,
                                "train_n": 24,
                                "test_n": 6 + fold_index,
                                "dimension": 3 if space == "X-space" else 1,
                                "representation_id": representation,
                                "representation_kind": representation,
                                "embedding_model": "none",
                                "status": "ok",
                                "error": None,
                            }
                        )
    return pd.DataFrame.from_records(rows)


def _source_distances(
    config: AnalysisConfig,
    smoke: bool,
    *,
    migrate_legacy_layout: bool,
) -> pd.DataFrame:
    if smoke:
        return _synthetic_distances(config)
    if migrate_legacy_layout:
        paths = (
            config.migration.legacy_ofm_split_distances,
            config.migration.legacy_composition_split_distances,
        )
    else:
        paths = (
            config.result_dir("ofm") / "csv" / "split_distances.csv",
            config.result_dir("composition") / "csv" / "split_distances.csv",
        )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"required fold-distance archive is missing: {path}")
    frames = [pd.read_csv(path) for path in paths]
    if not migrate_legacy_layout:
        # Each profile is self-contained and therefore repeats the eight native tasks.
        # Use OFM as the canonical native source and append only the paired composition rows.
        frames[1] = frames[1][
            frames[1]["representation_id"].astype(str).eq("composition_fraction_v1")
        ]
    combined = pd.concat(frames, ignore_index=True)
    identity_columns = ["task_id", "method_short", "fold", "space", "representation_id"]
    if combined.duplicated(identity_columns).any():
        raise ValueError("distance archives contain duplicate fold-space identities")
    return combined


def _canonical_structure_text(value: Any) -> str:
    if pd.isna(value):
        raise ValueError("structure values must not be missing")
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def _sequence_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _load_paired_source_identity(
    config: AnalysisConfig,
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    frames: dict[str, pd.DataFrame] = {}
    targets: dict[str, np.ndarray] = {}
    structures: dict[str, list[str]] = {}
    source_hashes: dict[str, str] = {}
    configured_ids: dict[str, np.ndarray] = {}
    for task in config.tasks:
        frame = pd.read_csv(task.data_path)
        required = {task.target_column, task.structure_column}
        if task.id_column is not None:
            required.add(task.id_column)
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"paired source {task.task_id} is missing columns: {missing}")
        target = pd.to_numeric(frame[task.target_column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(target).all():
            raise ValueError(f"{task.task_id} target contains non-finite values")
        canonical = [_canonical_structure_text(value) for value in frame[task.structure_column]]
        if task.id_column is not None:
            raw = frame[task.id_column]
            ids = raw.astype(str).str.strip().to_numpy()
            if raw.isna().any() or pd.Index(ids).has_duplicates or any(not value for value in ids):
                raise ValueError(f"{task.task_id} source IDs must be unique and non-blank")
            configured_ids[task.task_id] = ids
        frames[task.task_id] = frame
        targets[task.task_id] = target
        structures[task.task_id] = canonical
        source_hashes[task.task_id] = sha256_file(task.data_path)
    if len({len(frame) for frame in frames.values()}) != 1:
        raise ValueError("paired task data must have identical row counts")
    first_task, second_task = config.tasks
    first = structures[first_task.task_id]
    second = structures[second_task.task_id]
    if first != second:
        mismatch = next(
            index
            for index, (left, right) in enumerate(zip(first, second, strict=True))
            if left != right
        )
        raise ValueError(f"paired task canonical structures differ at source index {mismatch}")
    if bool(first_task.id_column) != bool(second_task.id_column):
        raise ValueError("paired tasks must both use shared source IDs or source-index identity")
    if first_task.id_column is None:
        shared_ids = np.asarray(
            [f"{config.shared_identity_prefix}-{index}" for index in range(len(first))]
        )
        mode = "source_index_and_canonical_structure"
        fallback = "paired source CSVs do not provide a shared ID column"
    else:
        left_ids = configured_ids[first_task.task_id]
        right_ids = configured_ids[second_task.task_id]
        if not np.array_equal(left_ids, right_ids):
            raise ValueError("paired task source IDs are not exactly row-aligned")
        shared_ids = left_ids
        mode = "configured_shared_id_column_and_canonical_structure"
        fallback = None
    identity = pd.DataFrame(
        {
            "source_index": np.arange(len(shared_ids), dtype=int),
            "sample_id": shared_ids,
            "canonical_structure_sha256": [
                hashlib.sha256(value.encode("utf-8")).hexdigest() for value in first
            ],
        }
    )
    metadata = {
        "mode": mode,
        "fallback_reason": fallback,
        "shared_id_prefix": config.shared_identity_prefix,
        "sample_count": len(shared_ids),
        "structure_sequence_sha256": _sequence_digest(first),
        "source_csv_sha256": source_hashes,
    }
    return frames, targets, identity, metadata


def _split_source_indices(
    frame: pd.DataFrame,
    task: TaskConfig,
    source: pd.DataFrame,
) -> tuple[np.ndarray, set[str]]:
    if "__source_index__" in frame:
        numeric = pd.to_numeric(frame["__source_index__"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"{task.task_id} split has invalid __source_index__ values")
        return numeric.astype(int), set()
    if task.id_column is not None and task.id_column in frame and task.id_column in source:
        lookup = pd.Series(np.arange(len(source)), index=source[task.id_column].astype(str))
        mapped = frame[task.id_column].astype(str).map(lookup)
        if mapped.isna().any():
            raise ValueError(f"{task.task_id} split IDs do not map to the paired source")
        return mapped.to_numpy(dtype=int), set()
    if "ID" not in frame:
        raise ValueError(f"{task.task_id} split has no auditable source-index identity")
    indices: list[int] = []
    prefixes: set[str] = set()
    for value in frame["ID"].astype(str):
        prefix, separator, suffix = value.rpartition("-")
        if not separator or not prefix or not suffix.isdecimal():
            raise ValueError(f"{task.task_id} split ID cannot map to a source index: {value}")
        prefixes.add(prefix)
        indices.append(int(suffix))
    return np.asarray(indices, dtype=int), prefixes


def _map_split_to_shared_identity(
    train: pd.DataFrame,
    test: pd.DataFrame,
    task: TaskConfig,
    source: pd.DataFrame,
    shared_ids: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapped_frames: list[pd.DataFrame] = []
    all_indices: list[np.ndarray] = []
    prefixes: set[str] = set()
    for role, frame in (("train", train), ("test", test)):
        indices, observed_prefixes = _split_source_indices(frame, task, source)
        prefixes.update(observed_prefixes)
        if len(indices) != len(np.unique(indices)) or (indices < 0).any() or (indices >= len(source)).any():
            raise ValueError(f"{task.task_id} {role} split indices are duplicate or out of range")
        required = {task.structure_column, task.target_column}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{task.task_id} {role} split is missing validation columns: {missing}")
        observed_structures = [_canonical_structure_text(value) for value in frame[task.structure_column]]
        expected_structures = [
            _canonical_structure_text(value) for value in source.iloc[indices][task.structure_column]
        ]
        if observed_structures != expected_structures:
            raise ValueError(f"{task.task_id} {role} structures do not match source rows")
        observed_target = pd.to_numeric(frame[task.target_column], errors="coerce").to_numpy(dtype=float)
        expected_target = pd.to_numeric(source.iloc[indices][task.target_column], errors="coerce").to_numpy(dtype=float)
        if not np.array_equal(observed_target, expected_target):
            raise ValueError(f"{task.task_id} {role} targets do not match source rows")
        mapped = frame.copy()
        mapped["sample_id"] = shared_ids[indices]
        mapped_frames.append(mapped)
        all_indices.append(indices)
    if prefixes and len(prefixes) != 1:
        raise ValueError(f"{task.task_id} split uses inconsistent generated ID prefixes: {prefixes}")
    combined = np.concatenate(all_indices)
    if len(combined) != len(source) or not np.array_equal(np.sort(combined), np.arange(len(source))):
        raise ValueError(f"{task.task_id} split does not form a complete source partition")
    return mapped_frames[0], mapped_frames[1]


def _normalise_native_ids(train: pd.DataFrame, test: pd.DataFrame, split: SeveritySplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    for column in ("ID", "__row_id__", "__source_index__"):
        if column in train and column in test:
            mapped: list[pd.DataFrame] = []
            for frame in (train, test):
                result = frame.copy()
                raw = result[column]
                ids = raw.astype(str).str.strip()
                if raw.isna().any() or ids.duplicated().any() or ids.eq("").any():
                    raise ValueError(f"{split.key} has invalid {column} identity")
                result["sample_id"] = ids.to_numpy()
                mapped.append(result)
            if set(mapped[0]["sample_id"]).intersection(mapped[1]["sample_id"]):
                raise ValueError(f"{split.key} train/test IDs overlap")
            return mapped[0], mapped[1]
    raise ValueError(f"{split.key} has no shared sample identity column")


def _smoke_target(config: AnalysisConfig, task: str, count: int) -> np.ndarray:
    base = np.linspace(0, 1, count)
    if task == config.paired_tasks[0]:
        return base + 0.15 * np.sin(np.linspace(0, 4 * np.pi, count))
    if task == config.paired_tasks[1]:
        return base + 0.35 * np.cos(np.linspace(0, 3 * np.pi, count))
    task_index = config.task_order.index(task)
    return (
        base
        + task_index * 0.1
        + 0.025 * (task_index + 1) * np.sin(np.linspace(0, 3 * np.pi, count))
    )


def _smoke_evaluation_folds(config: AnalysisConfig) -> list[EvaluationFold]:
    folds: list[EvaluationFold] = []
    count = 30
    for task_index, task in enumerate(config.task_order):
        representations = ("native",)
        if task in config.paired_tasks:
            representations = ("ofm", "composition_fraction_v1")
        ids = np.asarray(
            [
                f"{config.shared_identity_prefix}-{index}"
                if task in config.paired_tasks
                else f"{task.lower().replace(' ', '_')}-{index}"
                for index in range(count)
            ]
        )
        target = _smoke_target(config, task, count)
        for rep_index, representation in enumerate(representations):
            frame = pd.DataFrame(
                {
                    "sample_id": ids,
                    "feature_alpha": np.linspace(-1, 1, count),
                    "feature_beta": np.cos(np.linspace(0, 2, count)) * (rep_index + 1),
                    "response": target,
                }
            )
            for fold_index in range(5):
                test_mask = np.arange(count) % 5 == fold_index
                folds.append(
                    EvaluationFold(
                        task_id=task,
                        protocol="RandomCV",
                        fold=f"fold_{fold_index}",
                        representation_id=representation,
                        representation_kind=representation,
                        target_column="response",
                        id_column="sample_id",
                        feature_columns=("feature_alpha", "feature_beta"),
                        train=frame.loc[~test_mask].reset_index(drop=True),
                        test=frame.loc[test_mask].reset_index(drop=True),
                    )
                )
            if task in config.paired_tasks:
                high = tail_membership(target, 0.2)
                folds.append(
                    EvaluationFold(
                        task_id=task,
                        protocol="Extrapolation",
                        fold="single",
                        representation_id=representation,
                        representation_kind=representation,
                        target_column="response",
                        id_column="sample_id",
                        feature_columns=("feature_alpha", "feature_beta"),
                        train=frame.loc[~high].reset_index(drop=True),
                        test=frame.loc[high].reset_index(drop=True),
                    )
                )
    return folds


def _production_evaluation_folds(
    config: AnalysisConfig,
    sources: Mapping[str, pd.DataFrame],
    identity: pd.DataFrame,
    *,
    composition_split_root: Path | None = None,
) -> list[EvaluationFold]:
    shared_ids = identity["sample_id"].astype(str).to_numpy()
    task_lookup = {task.task_id: task for task in config.tasks}
    roots = [config.splits_root]
    if composition_split_root is not None and composition_split_root != config.splits_root:
        roots.append(composition_split_root)
    discovered: list[SeveritySplit] = []
    for root in roots:
        discovered.extend(
            discover_splits(
                root,
                project_root=config.project_root,
                tasks=config.task_order,
                methods=("RandCV", "Extra."),
            )
        )
    splits: list[SeveritySplit] = []
    seen: set[tuple[str, str, str, str]] = set()
    for split in discovered:
        if split.task_id in config.paired_tasks:
            keep = split.representation_id in {"ofm", "composition_fraction_v1"}
        else:
            keep = split.representation_id == "native" and split.method_short == "RandCV"
        if not keep:
            continue
        key = (split.task_id, split.method_short, split.fold, split.representation_id)
        if key in seen:
            continue
        seen.add(key)
        splits.append(split)
    folds: list[EvaluationFold] = []
    for split in splits:
        train, test = load_frames(split)
        if split.task_id in config.paired_tasks:
            task = task_lookup[split.task_id]
            if split.target != task.target_column:
                raise ValueError(f"{split.task_id} target differs from configured source")
            train, test = _map_split_to_shared_identity(
                train,
                test,
                task,
                sources[task.task_id],
                shared_ids,
            )
        else:
            train, test = _normalise_native_ids(train, test, split)
        folds.append(
            EvaluationFold(
                task_id=split.task_id,
                protocol="RandomCV" if split.method_short == "RandCV" else "Extrapolation",
                fold=split.fold,
                representation_id=split.representation_id,
                representation_kind=split.representation_kind,
                target_column=split.target,
                id_column="sample_id",
                feature_columns=split.feature_columns,
                train=train,
                test=test,
            )
        )
    rank = {task: index for index, task in enumerate(config.task_order)}
    folds.sort(
        key=lambda fold: (
            rank[fold.task_id],
            fold.protocol,
            fold.fold,
            fold.representation_id,
        )
    )
    random_count = sum(fold.protocol == "RandomCV" for fold in folds)
    extra_count = sum(fold.protocol == "Extrapolation" for fold in folds)
    if len(folds) != 64 or random_count != 60 or extra_count != 4:
        raise ValueError(
            f"expected 64 model folds (60 RandomCV + 4 Extrapolation), found "
            f"{len(folds)} ({random_count} + {extra_count})"
        )
    return folds


def _load_cached_model_evaluation(
    component_dir: Path,
    feature_audit_dir: Path,
) -> ModelEvaluationResult:
    required = {
        "predictions": component_dir / "predictions.csv",
        "fold_metrics": component_dir / "fold_metrics.csv",
        "task_metrics": component_dir / "task_metrics.csv",
        "inner_tuning": component_dir / "inner_tuning.csv",
        "model_manifest": component_dir / "model_manifest.csv",
        "audit_index": feature_audit_dir / "feature_audit_index.csv",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "canonical model components are absent; rerun with --force-model-runs: "
            f"{missing}"
        )
    audit_index = pd.read_csv(required["audit_index"])
    transformed: dict[tuple[str, str, str, str], pd.DataFrame] = {}
    selected = audit_index[audit_index["artifact_type"].eq("model_input_test")]
    for row in selected.itertuples(index=False):
        path = feature_audit_dir / str(row.path)
        if not path.is_file() or sha256_file(path) != str(row.sha256):
            raise ValueError(f"cached transformed-test artifact is invalid: {path}")
        key = (str(row.task_id), str(row.protocol), str(row.fold), str(row.representation_id))
        transformed[key] = pd.read_parquet(path)
    result = ModelEvaluationResult(
        predictions=pd.read_csv(required["predictions"]),
        fold_metrics=pd.read_csv(required["fold_metrics"]),
        task_metrics=pd.read_csv(required["task_metrics"]),
        inner_tuning=pd.read_csv(required["inner_tuning"]),
        model_manifest=pd.read_csv(required["model_manifest"]),
        transformed_tests=transformed,
    )
    if len(result.fold_metrics) != 64 or len(result.model_manifest) != 64 or len(transformed) != 24:
        raise ValueError("cached model component does not satisfy the 64-fold/24-audit contract")
    return result


def _model_evaluation(
    config: AnalysisConfig,
    folds: Sequence[EvaluationFold],
    output_dir: Path,
    *,
    smoke: bool,
    force_model_runs: bool,
) -> ModelEvaluationResult:
    if not smoke and not force_model_runs:
        return _load_cached_model_evaluation(output_dir, output_dir.parents[1] / "feature_audit")
    settings = NestedEvaluationSettings(
        candidates=({},) if smoke else config.model_candidates,
        inner_splits=2 if smoke else config.inner_splits,
        tuning_seed=config.tuning_seed,
        model_seed=config.model_seed,
        thread_count=config.model_thread_count,
        output_dir=None if smoke else output_dir,
        save_models=not smoke,
    )
    if smoke:

        def builder(_params: Mapping[str, Any], _seed: int, _threads: int) -> Any:
            return LinearRegression()

    else:
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:  # pragma: no cover - environment gate
            raise RuntimeError("CatBoost is required for the forced model workflow") from exc

        def builder(params: Mapping[str, Any], seed: int, threads: int) -> Any:
            return CatBoostRegressor(
                **dict(params),
                loss_function="RMSE",
                random_seed=seed,
                thread_count=threads,
                allow_writing_files=False,
                verbose=False,
            )

    result = evaluate_nested_model_folds(folds, builder, settings)
    if len(result.fold_metrics) != 64:
        raise ValueError(f"expected 64 evaluated model folds, found {len(result.fold_metrics)}")
    return result


_MODEL_PARTITION_COUNTS = {"ofm": 12, "composition": 12, "shared_native": 40}
_MODEL_REPRESENTATION_ROUTES = {
    "ofm": "ofm",
    "composition_fraction_v1": "composition",
    "native": "shared_native",
}


def _model_partition_destinations(output_dir: Path) -> dict[str, ModelPartitionDestination]:
    return {
        "ofm": ModelPartitionDestination(
            output_dir / "ofm" / "model_training",
            output_dir / "ofm" / "predictions" / "predictions.csv",
        ),
        "composition": ModelPartitionDestination(
            output_dir / "composition" / "model_training",
            output_dir / "composition" / "predictions" / "predictions.csv",
        ),
        "shared_native": ModelPartitionDestination(
            output_dir / "comparison" / "shared_native_model_runs",
            output_dir / "comparison" / "shared_native_model_runs" / "predictions.csv",
        ),
    }


def _smoke_model_manifest(evaluation: ModelEvaluationResult) -> pd.DataFrame:
    manifest = evaluation.fold_metrics[
        [
            "task_id",
            "protocol",
            "fold",
            "representation_id",
            "model_seed",
            "train_n",
            "test_n",
            "raw_feature_count",
            "active_feature_count",
            "best_params",
            "parameter_hash",
        ]
    ].rename(columns={"train_n": "fit_size", "best_params": "params"})
    manifest["model_path"] = ""
    manifest["preprocessor_path"] = ""
    manifest["model_sha256"] = ""
    manifest["preprocessor_sha256"] = ""
    manifest["raw_feature_order"] = "synthetic"
    manifest["active_feature_order"] = "synthetic"
    manifest["preprocessor_metadata"] = "{\"fit_scope\":\"train_only\"}"
    manifest["artifact_materialization"] = "smoke_not_retained"
    return manifest


def _write_smoke_model_partitions(
    evaluation: ModelEvaluationResult,
    output_dir: Path,
) -> ModelEvaluationResult:
    manifest = _smoke_model_manifest(evaluation)
    destinations = _model_partition_destinations(output_dir)
    tables = {
        "fold_metrics.csv": evaluation.fold_metrics,
        "task_metrics.csv": evaluation.task_metrics,
        "inner_tuning.csv": evaluation.inner_tuning,
        "model_manifest.csv": manifest,
    }
    for partition_id, destination in destinations.items():
        representation_ids = [
            representation
            for representation, route in _MODEL_REPRESENTATION_ROUTES.items()
            if route == partition_id
        ]
        destination.component_dir.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            selected = table[table["representation_id"].isin(representation_ids)].reset_index(
                drop=True
            )
            if name == "model_manifest.csv" and len(selected) != _MODEL_PARTITION_COUNTS[partition_id]:
                raise ValueError(f"unexpected smoke model count for {partition_id}: {len(selected)}")
            atomic_write_csv(destination.component_dir / name, selected)
        selected_predictions = evaluation.predictions[
            evaluation.predictions["representation_id"].isin(representation_ids)
        ].reset_index(drop=True)
        atomic_write_csv(destination.predictions_path, selected_predictions)
    return ModelEvaluationResult(
        predictions=evaluation.predictions,
        fold_metrics=evaluation.fold_metrics,
        task_metrics=evaluation.task_metrics,
        inner_tuning=evaluation.inner_tuning,
        model_manifest=manifest,
        transformed_tests=evaluation.transformed_tests,
    )


def _schema_v3_model_evaluation(
    config: AnalysisConfig,
    folds: Sequence[EvaluationFold],
    output_dir: Path,
    *,
    smoke: bool,
    migrate_legacy_layout: bool,
    force_model_runs: bool,
) -> ModelEvaluationResult:
    if smoke:
        evaluation = _model_evaluation(
            config,
            folds,
            output_dir / ".smoke_model_source",
            smoke=True,
            force_model_runs=True,
        )
        return _write_smoke_model_partitions(evaluation, output_dir)
    destinations = _model_partition_destinations(output_dir)
    if not migrate_legacy_layout and not force_model_runs:
        return load_partitioned_model_evaluation(
            destinations,
            expected_model_counts=_MODEL_PARTITION_COUNTS,
        )
    temporary_source = output_dir / ".model_evaluation_source"
    if force_model_runs:
        evaluation = _model_evaluation(
            config,
            folds,
            temporary_source,
            smoke=False,
            force_model_runs=True,
        )
        source_component = temporary_source
    else:
        source_component = (
            config.migration.legacy_elastic_root
            / "representation_comparison"
            / "components"
            / "model_runs"
        )
        source_audit = (
            config.migration.legacy_elastic_root
            / "representation_comparison"
            / "feature_audit"
        )
        evaluation = _load_cached_model_evaluation(source_component, source_audit)
    partition_model_evaluation(
        evaluation,
        source_component_dir=source_component,
        destinations=destinations,
        representation_routes=_MODEL_REPRESENTATION_ROUTES,
        expected_model_counts=_MODEL_PARTITION_COUNTS,
    )
    if force_model_runs:
        shutil.rmtree(temporary_source, ignore_errors=True)
    return evaluation


def _smoke_task_sources(
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    count = 30
    composition = pd.DataFrame(
        {
            "component_red": (np.arange(count) % 3 == 0).astype(float) + 0.2,
            "component_green": (np.arange(count) % 4 == 0).astype(float) + 0.1,
            "component_blue": (np.arange(count) % 5 == 0).astype(float) + 0.3,
        }
    )
    targets = {task: _smoke_target(config, task, count) for task in config.paired_tasks}
    structures = [f"smoke-{index}" for index in range(count)]
    identity = pd.DataFrame(
        {
            "source_index": np.arange(count, dtype=int),
            "sample_id": [f"{config.shared_identity_prefix}-{index}" for index in range(count)],
            "canonical_structure_sha256": [
                hashlib.sha256(value.encode()).hexdigest() for value in structures
            ],
        }
    )
    metadata = {
        "mode": "synthetic_source_index",
        "fallback_reason": None,
        "shared_id_prefix": config.shared_identity_prefix,
        "sample_count": count,
        "structure_sequence_sha256": _sequence_digest(structures),
        "source_csv_sha256": {},
    }
    return composition, targets, identity, metadata


def _production_composition_matrix(
    config: AnalysisConfig,
    source_count: int,
    *,
    composition_split_root: Path | None = None,
) -> pd.DataFrame:
    split_root = config.splits_root if composition_split_root is None else composition_split_root
    splits = discover_splits(
        split_root,
        project_root=config.project_root,
        tasks=(config.paired_tasks[0],),
        methods=("Extra.",),
    )
    matching = [split for split in splits if split.representation_id == "composition_fraction_v1"]
    if len(matching) != 1:
        raise ValueError(f"expected one composition Extra. split, found {len(matching)}")
    split = matching[0]
    if split.trace_features_path is None:
        raise FileNotFoundError("composition trace features are required")
    features = pd.read_parquet(split.trace_features_path)
    if "__source_index__" not in features or features["__source_index__"].duplicated().any():
        raise ValueError("composition trace features lack unique source indices")
    features = features.sort_values("__source_index__", kind="stable").reset_index(drop=True)
    indices = pd.to_numeric(features["__source_index__"], errors="coerce").to_numpy()
    if not np.array_equal(indices, np.arange(source_count)):
        raise ValueError("composition trace features do not cover source row order")
    composition = features.loc[:, list(split.feature_columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(composition.to_numpy(dtype=float)).all():
        raise ValueError("composition feature matrix contains non-finite values")
    return composition.reset_index(drop=True)


def _canonical_paired_matrices(
    folds: Sequence[EvaluationFold],
    identity: pd.DataFrame,
    paired_tasks: Sequence[str],
) -> dict[str, pd.DataFrame]:
    rank = {sample: index for index, sample in enumerate(identity["sample_id"].astype(str))}
    matrices: dict[str, pd.DataFrame] = {}
    for representation in ("ofm", "composition_fraction_v1"):
        task_matrices: list[pd.DataFrame] = []
        for task in paired_tasks:
            selected = next(
                fold
                for fold in folds
                if fold.task_id == task
                and fold.protocol == "RandomCV"
                and fold.fold == "fold_0"
                and fold.representation_id == representation
            )
            combined = pd.concat([selected.train, selected.test], ignore_index=True)
            matrix = combined.loc[:, ["sample_id", *selected.feature_columns]].copy()
            matrix["_rank"] = matrix["sample_id"].astype(str).map(rank)
            if matrix["_rank"].isna().any() or matrix["sample_id"].duplicated().any():
                raise ValueError(f"{task}/{representation} cannot form a canonical feature matrix")
            matrix = matrix.sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)
            task_matrices.append(matrix)
        left, right = task_matrices
        if list(left.columns) != list(right.columns) or not left["sample_id"].equals(right["sample_id"]):
            raise ValueError(f"paired tasks have different {representation} feature identities")
        left_values = left.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        right_values = right.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not np.allclose(left_values, right_values, equal_nan=True, rtol=0, atol=0):
            raise ValueError(f"paired tasks have different {representation} feature values")
        matrices[representation] = left
    return matrices


def _fold_membership(folds: Sequence[EvaluationFold]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for fold in folds:
        for role, frame in (("train", fold.train), ("test", fold.test)):
            rows.extend(
                {
                    "task_id": fold.task_id,
                    "protocol": fold.protocol,
                    "fold": fold.fold,
                    "representation_id": fold.representation_id,
                    "sample_id": str(sample_id),
                    "role": role,
                }
                for sample_id in frame[fold.id_column]
            )
    table = pd.DataFrame.from_records(rows)
    if table.duplicated(
        ["task_id", "protocol", "fold", "representation_id", "sample_id"]
    ).any():
        raise ValueError("fold membership contains duplicate sample roles")
    return table


def _supporting_source(config: AnalysisConfig, name: str) -> Path | None:
    cached = config.result_dir("comparison") / "supporting_sources" / f"{name}.csv"
    if cached.is_file():
        return cached
    migration_source = config.migration.supporting_sources.get(name)
    return migration_source if migration_source is not None and migration_source.is_file() else None


def _feature_catalog(
    config: AnalysisConfig,
    matrices: Mapping[str, pd.DataFrame],
    *,
    smoke: bool,
) -> pd.DataFrame:
    semantic: dict[str, str] = {}
    attribution = _supporting_source(config, "ofm_feature_attribution")
    if not smoke and attribution is not None and attribution.is_file():
        table = pd.read_csv(attribution, usecols=["feature", "orbital_pair"])
        semantic = (
            table.drop_duplicates("feature").set_index("feature")["orbital_pair"].astype(str).to_dict()
        )
    rows: list[dict[str, Any]] = []
    for representation, matrix in matrices.items():
        for index, feature in enumerate(matrix.columns[1:]):
            rows.append(
                {
                    "representation_id": representation,
                    "feature_index": index,
                    "feature_name": feature,
                    "feature_kind": "orbital_field_matrix" if representation == "ofm" else "element_fraction",
                    "semantic_label": semantic.get(str(feature), str(feature)),
                }
            )
    return pd.DataFrame.from_records(rows)


def _select_profile_source_rows(
    distances: pd.DataFrame,
    profile: ProfileConfig,
) -> pd.DataFrame:
    selected = [
        distances[
            distances["task_id"].astype(str).eq(task)
            & distances["representation_id"].astype(str).eq(representation)
        ]
        for task, representation in profile.task_representations.items()
    ]
    result = pd.concat(selected, ignore_index=True)
    if result.empty:
        raise ValueError(f"profile {profile.profile_id} has no source distance rows")
    return result


def _profile_task_sources(
    profile: ProfileConfig,
    task_order: Sequence[str],
    paired_tasks: Sequence[str],
) -> pd.DataFrame:
    paired = set(paired_tasks)
    return pd.DataFrame(
        {
            "profile_id": profile.profile_id,
            "task_id": task_order,
            "representation_id": [profile.task_representations[task] for task in task_order],
            "role": [
                "paired_representation" if task in paired else "native_task_representation"
                for task in task_order
            ],
        }
    )


def _filter_profile_model_table(
    table: pd.DataFrame,
    profile: ProfileConfig,
    *,
    protocol: str = "RandomCV",
) -> pd.DataFrame:
    rows = [
        table[
            table["task_id"].astype(str).eq(task)
            & table["representation_id"].astype(str).eq(representation)
            & table["protocol"].astype(str).eq(protocol)
        ]
        for task, representation in profile.task_representations.items()
    ]
    result = pd.concat(rows, ignore_index=True)
    return result


def _task_cluster_fold_statistics(folds: pd.DataFrame, profile_id: str, seed: int, replicates: int) -> pd.DataFrame:
    ood = folds[~folds["method_short"].eq("RandCV")].copy()
    task_means = ood.groupby("task_id", sort=False)[["Rx", "Ry"]].mean()
    observed = float(pearsonr(task_means["Rx"], task_means["Ry"]).statistic)
    tasks = list(task_means.index)
    rng = np.random.default_rng(seed)
    bootstrap: list[float] = []
    for _ in range(replicates):
        chosen = rng.integers(0, len(tasks), len(tasks))
        x = task_means["Rx"].to_numpy()[chosen]
        y = task_means["Ry"].to_numpy()[chosen]
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            bootstrap.append(float(pearsonr(x, y).statistic))
    return pd.DataFrame(
        [
            {
                "profile_id": profile_id,
                "statistic": "task_aggregate_pearson",
                "effective_task_count": len(tasks),
                "randcv_included": False,
                "observed": observed,
                "ci_low": float(np.quantile(bootstrap, 0.025)),
                "ci_high": float(np.quantile(bootstrap, 0.975)),
                "bootstrap_valid_replicates": len(bootstrap),
                "bootstrap_replicates": replicates,
                "seed": seed,
            }
        ]
    )


def _tail_severity(
    matrices: Mapping[str, pd.DataFrame],
    targets: Mapping[str, np.ndarray],
    identity: pd.DataFrame,
    profiles: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
    config: AnalysisConfig,
    *,
    smoke: bool,
) -> pd.DataFrame:
    reference_rows = pd.concat([folds for folds, _summary in profiles.values()])
    reference_rows = reference_rows.drop_duplicates(["task_id", "representation_id"])
    identity_ids = identity["sample_id"].astype(str).tolist()
    rows: list[dict[str, Any]] = []
    for task, target in targets.items():
        for representation, raw_matrix in matrices.items():
            matrix = raw_matrix.copy()
            if matrix["sample_id"].astype(str).tolist() != identity_ids:
                raise ValueError("tail feature matrix does not follow shared identity order")
            feature_columns = tuple(map(str, matrix.columns[1:]))
            matrix["__target__"] = target
            reference = reference_rows[
                reference_rows["task_id"].eq(task)
                & reference_rows["representation_id"].eq(representation)
            ]
            if len(reference) != 1:
                raise ValueError(f"missing tail reference for {task}/{representation}")
            wx_random = float(reference["Wx_random"].iloc[0])
            wy_random = float(reference["Wy_random"].iloc[0])
            for fraction in config.tail_fractions:
                membership = tail_membership(target, fraction)
                train = matrix.loc[~membership].reset_index(drop=True)
                test = matrix.loc[membership].reset_index(drop=True)
                result = split_distances(
                    train,
                    test,
                    feature_columns=feature_columns,
                    target_column="__target__",
                    settings=_TAIL_W_SETTINGS,
                    keep_feature_relevance=False,
                )
                wx = float(result["X-space"].distance)
                wy = float(result["Y-space"].distance)
                rows.append(
                    {
                        "task_id": task,
                        "representation_id": representation,
                        "tail_fraction": fraction,
                        "train_n": len(train),
                        "test_n": len(test),
                        "Wx": wx,
                        "Wy": wy,
                        "Wx_random": wx_random,
                        "Wy_random": wy_random,
                        "Rx": wx / wx_random,
                        "Ry": wy / wy_random,
                    }
                )
                del result, train, test
                gc.collect()
    table = pd.DataFrame.from_records(rows)
    if not smoke:
        canonical = table[np.isclose(table["tail_fraction"], 0.2)]
        for profile_id, (folds, _summary) in profiles.items():
            representation = _PROFILE_REPRESENTATIONS[profile_id]
            expected = folds[
                folds["task_id"].isin(config.paired_tasks)
                & folds["representation_id"].eq(representation)
                & folds["method_short"].eq("Extra.")
            ][["task_id", "Rx", "Ry"]]
            observed = canonical[canonical["representation_id"].eq(representation)][
                ["task_id", "Rx", "Ry"]
            ]
            merged = expected.merge(observed, on="task_id", suffixes=("_expected", "_observed"), validate="one_to_one")
            if not np.allclose(
                merged[["Rx_expected", "Ry_expected"]],
                merged[["Rx_observed", "Ry_observed"]],
                rtol=1e-8,
                atol=1e-10,
            ):
                raise ValueError(f"20% tail sensitivity does not reproduce {profile_id} Extra. severity")
    return table


def _structural_descriptors(
    config: AnalysisConfig,
    identity: pd.DataFrame,
    *,
    smoke: bool,
) -> pd.DataFrame:
    if smoke:
        x = np.linspace(0, 1, len(identity))
        return pd.DataFrame(
            {
                "sample_id": identity["sample_id"],
                "density_g_cm3": 3 + x,
                "volume_per_atom_a3": 20 - x,
                "packing_fraction": 0.5 + 0.1 * x,
                "mean_coordination": 6 + x,
                "sd_coordination": 1 + 0.2 * x,
            }
        )
    cached_path = config.result_dir("comparison") / "chemistry" / "structural_features.csv"
    migration_path = config.migration.supporting_sources.get("structural_features")
    columns = [
        "sample_id",
        "density_g_cm3",
        "volume_per_atom_a3",
        "packing_fraction",
        "mean_coordination",
        "sd_coordination",
    ]
    if cached_path.is_file():
        table = pd.read_csv(cached_path)
        missing = sorted(set(columns).difference(table.columns))
        if missing:
            raise ValueError(f"canonical structural cache is incomplete: {missing}")
        if table["sample_id"].duplicated().any():
            raise ValueError("canonical structural cache contains duplicate sample IDs")
        expected_ids = identity["sample_id"].astype(str)
        lookup = table.assign(sample_id=table["sample_id"].astype(str)).set_index("sample_id")
        if set(lookup.index) != set(expected_ids):
            raise ValueError("canonical structural cache does not match shared sample IDs")
        table = lookup.loc[expected_ids].reset_index()
        numeric = table[columns[1:]].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("canonical structural cache contains non-finite descriptors")
        table.loc[:, columns[1:]] = numeric
        return table.loc[:, columns].reset_index(drop=True)
    path = migration_path
    if path is None or not path.is_file():
        raise FileNotFoundError("validated structural_features source is required")
    table = pd.read_csv(path)
    required = {*columns, "status"}
    missing = sorted(required.difference(table.columns))
    if missing or not table["status"].astype(str).eq("ok").all():
        raise ValueError(f"structural feature source is incomplete: {missing}")
    indices: list[int] = []
    for value in table["sample_id"].astype(str):
        _prefix, separator, suffix = value.rpartition("-")
        if not separator or not suffix.isdecimal():
            raise ValueError(f"structural sample ID cannot map to source index: {value}")
        indices.append(int(suffix))
    table = table.assign(source_index=indices).sort_values("source_index", kind="stable")
    if not np.array_equal(table["source_index"].to_numpy(), np.arange(len(identity))):
        raise ValueError("structural feature source does not cover shared source order")
    table["sample_id"] = identity["sample_id"].to_numpy()
    return table.loc[:, columns].reset_index(drop=True)


def _copy_supporting_sources(config: AnalysisConfig, output_dir: Path, *, smoke: bool) -> list[Path]:
    if smoke:
        return []
    copied: list[Path] = []
    target_dir = output_dir / "supporting_sources"
    cached_dir = config.result_dir("comparison") / "supporting_sources"
    names = set(config.migration.supporting_sources)
    if cached_dir.is_dir():
        names.update(path.stem for path in cached_dir.glob("*.csv"))
    for name in sorted(names):
        source = _supporting_source(config, name)
        if source is None or source.suffix.lower() != ".csv":
            continue
        target = target_dir / f"{name}.csv"
        atomic_write_csv(target, pd.read_csv(source))
        copied.append(target)
    return copied


def _source_provenance(
    config: AnalysisConfig,
    output_dir: Path,
    identity_metadata: Mapping[str, Any],
    *,
    smoke: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not smoke:
        sources = {
            "ofm_split_distances": (
                config.result_dir("ofm") / "csv" / "split_distances.csv"
                if (config.result_dir("ofm") / "csv" / "split_distances.csv").is_file()
                else config.migration.legacy_ofm_split_distances
            ),
            "composition_split_distances": (
                config.result_dir("composition") / "csv" / "split_distances.csv"
                if (config.result_dir("composition") / "csv" / "split_distances.csv").is_file()
                else config.migration.legacy_composition_split_distances
            ),
            **{f"paired_source_{task.task_id}": task.data_path for task in config.tasks},
            **{
                f"supporting_{name}": path
                for name in set(config.migration.supporting_sources).union(
                    path.stem
                    for path in (
                        config.result_dir("comparison") / "supporting_sources"
                    ).glob("*.csv")
                )
                if (path := _supporting_source(config, name)) is not None
            },
        }
        for role, path in sources.items():
            if not path.is_file():
                continue
            rows.append(
                {
                    "source_role": role,
                    "path": path.resolve().relative_to(config.project_root).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "management_status": "external_read_only",
                }
            )
        legacy_root = config.migration.legacy_elastic_root / "composition_fraction"
        for path in sorted(legacy_root.rglob("*_with_composition.csv")):
            rows.append(
                {
                    "source_role": "legacy_unmanaged_feature_export",
                    "path": path.resolve().relative_to(config.project_root).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "management_status": "legacy_unmanaged_preserved",
                }
            )
    rows.append(
        {
            "source_role": "shared_identity_contract",
            "path": "identity/shared_identity_contract.json",
            "sha256": identity_metadata.get("structure_sequence_sha256", ""),
            "size_bytes": identity_metadata.get("sample_count", 0),
            "management_status": "generated_contract",
        }
    )
    return pd.DataFrame.from_records(rows)


def _write_data_dictionary(
    output_dir: Path,
    tables: Mapping[str, pd.DataFrame],
    identity_metadata: Mapping[str, Any],
) -> None:
    rows: list[dict[str, Any]] = []
    for table_name, frame in sorted(tables.items()):
        rows.append(
            {
                "artifact": table_name,
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "columns": ";".join(map(str, frame.columns)),
                "description": "Generated schema-v3 source-data table; see column names and report context.",
            }
        )
    dictionary = pd.DataFrame.from_records(rows)
    atomic_write_csv(output_dir / "data_dictionary.csv", dictionary)
    markdown = [
        "# Data dictionary",
        "",
        "All paths are relative to this three-directory schema-v3 bundle.",
        "",
        f"Shared identity mode: `{identity_metadata.get('mode')}`; sample count: "
        f"{identity_metadata.get('sample_count')}.",
        "",
        "| Artifact | Rows | Columns |",
        "|---|---:|---:|",
    ]
    markdown.extend(
        f"| `{row.artifact}` | {row.row_count} | {row.column_count} |"
        for row in dictionary.itertuples(index=False)
    )
    atomic_write_text(output_dir / "data_dictionary.md", "\n".join(markdown) + "\n")


def _claim_evidence(
    profile_metrics: Mapping[str, pd.DataFrame],
    profile_correlations: Mapping[str, pd.DataFrame],
    exclusive_chemistry: pd.DataFrame,
) -> pd.DataFrame:
    primary = profile_metrics["composition"]
    sensitivity = profile_metrics["ofm"]
    primary_pair = primary[
        primary["task_id"].str.contains("KVRH|GVRH", regex=True)
        & primary["method_short"].eq("Extra.")
    ]
    sensitivity_pair = sensitivity[
        sensitivity["task_id"].str.contains("KVRH|GVRH", regex=True)
        & sensitivity["method_short"].eq("Extra.")
    ]
    primary_criteria = exclusive_chemistry[
        exclusive_chemistry["metric"].isin(
            ["chemical_system_entropy", "bray_curtis_dispersion"]
        )
    ]
    concentration_supported = bool(
        len(primary_criteria) == 2
        and primary_criteria["difference_a_only_minus_b_only"].lt(0).all()
        and primary_criteria["q_value_two_sided"].lt(0.05).all()
    )
    all_10 = profile_correlations["composition"]
    all_10 = all_10[
        all_10["subset"].eq("all_10") & all_10["metric"].eq("pooled_r2")
    ]
    correlation_detected = bool(len(all_10) == 1 and float(all_10["pearson_p"].iloc[0]) < 0.05)
    rows = [
        {
            "claim_id": "composition_k_g_contrast",
            "status": "descriptive",
            "evidence_path": "comparison/csv/representation_severity.csv",
            "statement": (
                "Composition-profile K/G Extra. severities are reported as the primary result: "
                + "; ".join(
                    f"{row.task_id} Rx={row.Rx:.4g}" for row in primary_pair.itertuples(index=False)
                )
            ),
            "boundary": "Representation-specific descriptive evidence, not a physical law.",
        },
        {
            "claim_id": "representation_invariance",
            "status": "not_supported",
            "evidence_path": "comparison/csv/representation_severity.csv",
            "statement": (
                "OFM and composition K/G contrasts differ: "
                + "; ".join(
                    f"{row.task_id} OFM Rx={row.Rx:.4g}"
                    for row in sensitivity_pair.itertuples(index=False)
                )
            ),
            "boundary": "R_x must always be named with its representation.",
        },
        {
            "claim_id": "randomcv_predicts_rx",
            "status": "supported" if correlation_detected else "not_detected",
            "evidence_path": "composition/csv/correlations.csv",
            "statement": "The ten-task RandomCV-performance/Extra.-Rx association is descriptive.",
            "boundary": "A non-significant association does not prove strict independence.",
        },
        {
            "claim_id": "narrow_chemical_family",
            "status": "supported" if concentration_supported else "not_supported",
            "evidence_path": "comparison/chemistry/exclusive_diversity_contrasts.csv",
            "statement": "K-only versus G-only concentration criterion result.",
            "boundary": (
                "Both exclusive contrasts must be negative and FDR-significant; concentration "
                "relative to the full database alone is insufficient."
            ),
        },
        {
            "claim_id": "bonding_causality",
            "status": "not_supported",
            "evidence_path": "comparison/supporting_sources/ofm_feature_attribution.csv",
            "statement": "Transport attribution describes representation geometry only.",
            "boundary": "No causal bonding identification or experimental intervention is present.",
        },
    ]
    return pd.DataFrame.from_records(rows)


def _write_report(
    output_dir: Path,
    profile_summaries: Mapping[str, pd.DataFrame],
    profile_correlations: Mapping[str, pd.DataFrame],
    extrapolation_metrics: pd.DataFrame,
    element_frequency: pd.DataFrame,
    chemical_system_frequency: pd.DataFrame,
    diversity_summary: pd.DataFrame,
    exclusive_chemistry: pd.DataFrame,
    tail_severity: pd.DataFrame,
    structural: pd.DataFrame,
    claims: pd.DataFrame,
) -> None:
    lines = [
        "# Elastic Modulus Rx representation-aware evidence report",
        "",
        "This report is generated from schema-v3 tables; numerical conclusions are not hard-coded.",
        "",
        "## Primary raw-scale fold map",
        "",
        "The composition and OFM profiles each contain 240 individual environments. "
        "RandCV and LOCO folds are displayed separately at x=Rx and y=Ry on linear axes. RandCV folds "
        "are visible but excluded from OOD association statistics because they define the denominator.",
        "",
        "## Representation-specific Extra. severity",
        "",
    ]
    for profile_id, summary in profile_summaries.items():
        lines.append(f"### {profile_id}")
        extra = summary[
            summary["task_id"].str.contains("KVRH|GVRH", regex=True)
            & summary["method_short"].eq("Extra.")
        ]
        lines.extend(
            f"- {row.task_id}: Rx={row.Rx:.4g}, Ry={row.Ry:.4g}, "
            f"representation={row.representation_id}"
            for row in extra.itertuples(index=False)
        )
        all_10 = profile_correlations[profile_id]
        all_10 = all_10[all_10["subset"].eq("all_10")]
        for row in all_10.itertuples(index=False):
            lines.append(
                f"- {row.metric} versus Extra. Rx: Pearson r={row.pearson_r:.3f}, "
                f"p={row.pearson_p:.3f}; Spearman rho={row.spearman_rho:.3f}."
            )
        lines.append("")
    lines.extend(["## Canonical Top-20% model evaluation", ""])
    for row in extrapolation_metrics.itertuples(index=False):
        lines.append(
            f"- {row.task_id}/{row.representation_id}: RMSE={row.pooled_rmse:.4g}, "
            f"MAE={row.pooled_mae:.4g}, task-wide NRMSE={row.pooled_nrmse:.4g}, "
            f"test R2={row.pooled_r2:.4g}, RMSE/RandomCV={row.rmse_ratio_to_randomcv:.4g}."
        )
    composition_tail = tail_severity[
        tail_severity["representation_id"].eq("composition_fraction_v1")
    ]["Rx"]
    ofm_tail = tail_severity[tail_severity["representation_id"].eq("ofm")]["Rx"]
    lines.extend(["", "## Tail-fraction sensitivity", ""])
    lines.extend(
        f"- {row.task_id}/{row.representation_id}, top {int(round(100 * row.tail_fraction))}%: "
        f"Rx={row.Rx:.4g}, Ry={row.Ry:.4g}."
        for row in tail_severity.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            f"Across these tails, composition Rx ranges from {composition_tail.min():.3g} to "
            f"{composition_tail.max():.3g}, whereas OFM Rx ranges from {ofm_tail.min():.3g} to "
            f"{ofm_tail.max():.3g}; mechanism claims must remain threshold- and "
            "representation-specific.",
            "",
            "## Data-driven elemental and chemical-system patterns",
            "",
            "No material-family labels are imposed. Frequencies below are observed directly from "
            "the two fixed top-20% sets.",
            "",
        ]
    )
    selected_frequency = element_frequency[
        element_frequency["group"].isin(["High-K", "High-G"])
    ]
    top_elements = (
        selected_frequency.groupby("element", sort=False)["occurrence_frequency"]
        .max()
        .nlargest(8)
        .index
    )
    frequency_pivot = selected_frequency[
        selected_frequency["element"].isin(top_elements)
    ].pivot(index="element", columns="group", values="occurrence_frequency")
    lines.extend(
        f"- {element}: High-K={frequency_pivot.at[element, 'High-K']:.3f}; "
        f"High-G={frequency_pivot.at[element, 'High-G']:.3f}."
        for element in top_elements
    )
    for group in ("High-K", "High-G"):
        top_systems = chemical_system_frequency[
            chemical_system_frequency["group"].eq(group)
        ].nsmallest(5, "rank")
        lines.append("")
        lines.append(
            f"- {group} top systems: "
            + "; ".join(
                f"{row.chemical_system} ({row.frequency:.3%})"
                for row in top_systems.itertuples(index=False)
            )
            + "."
        )
    lines.extend(
        [
            "",
            "## Diversity relative to the complete database",
            "",
            "Each observed group is compared with random subsets of the same size. Chemical-system "
            "entropy is therefore rarefied; pooled element entropy also reports H/log(84) and exp(H). "
            "High-K/High-G overlap is handled explicitly through K-only, G-only, both, and neither groups.",
            "",
        ]
    )
    primary = diversity_summary[
        diversity_summary["group"].isin(["High-K", "High-G"])
        & diversity_summary["metric"].isin(
            ["pooled_element_entropy", "chemical_system_entropy", "bray_curtis_dispersion"]
        )
    ]
    lines.extend(
        f"- {row.group}/{row.metric}: observed={row.observed:.4g}, null mean={row.null_mean:.4g}, "
        f"z={row.z_score:.3f}, q={row.q_value_two_sided:.3g}."
        for row in primary.itertuples(index=False)
    )
    lines.extend(["", "## K-only versus G-only chemical contrast", ""])
    lines.extend(
        f"- {row.metric}: K-only minus G-only={row.difference_a_only_minus_b_only:.4g}, "
        f"95% CI [{row.bootstrap_ci_low:.4g}, {row.bootstrap_ci_high:.4g}], "
        f"q={row.q_value_two_sided:.3g}."
        for row in exclusive_chemistry.itertuples(index=False)
        if row.metric in {"chemical_system_entropy", "bray_curtis_dispersion"}
    )
    contrast = structural[structural["record_type"].eq("exclusive_contrast")]
    lines.extend(["", "## Exclusive structural contrast", ""])
    lines.extend(
        f"- {row.metric}: K-only minus G-only={row.a_only_minus_b_only:.4g}, "
        f"95% CI [{row.ci_low:.4g}, {row.ci_high:.4g}], q={row.q_value_two_sided:.3g}."
        for row in contrast.itertuples(index=False)
    )
    lines.extend(["", "## Claim boundaries", ""])
    lines.extend(
        f"- **{row.claim_id} — {row.status}:** {row.statement} {row.boundary}"
        for row in claims.itertuples(index=False)
    )
    atomic_write_text(
        output_dir / "report.md",
        "\n".join(lines) + "\n",
    )


def _write_profile_report(
    profile_dir: Path,
    profile_id: str,
    summary: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    label = "OFM" if profile_id == "ofm" else "Composition"
    pair = summary[
        summary["task_id"].str.contains("KVRH|GVRH", regex=True)
        & summary["method_short"].eq("Extra.")
    ]
    lines = [
        f"# {label} Elastic Modulus Rx profile",
        "",
        "This schema-v3 profile contains all ten tasks. Matbench K/G use the named "
        "representation; the other eight tasks use their native features and resolve model "
        "artifacts through `../comparison/shared_native_model_runs/manifest.json`.",
        "",
        "## Canonical top-20% severity",
        "",
    ]
    lines.extend(
        f"- {row.task_id}: Rx={row.Rx:.4g}, Ry={row.Ry:.4g}."
        for row in pair.itertuples(index=False)
    )
    lines.extend(["", "## Ten-task association", ""])
    lines.extend(
        f"- {row.metric}: Pearson r={row.pearson_r:.3f}, p={row.pearson_p:.3g}; "
        f"Spearman rho={row.spearman_rho:.3f}, p={row.spearman_p:.3g}."
        for row in correlations[correlations["subset"].eq("all_10")].itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "The ten-task associations are not detected at conventional significance levels. "
            "This does not prove strict independence, and RandomCV performance must not be "
            "interpreted as Extrapolation performance.",
            "",
            "## RandomCV performance versus Extrapolation Rx figures",
            "",
            "- `figures/rx_vs_random_cv_r2.png`",
            "- `figures/rx_vs_random_cv_nrmse.png`",
        ]
    )
    atomic_write_text(profile_dir / "report.md", "\n".join(lines) + "\n")


def _validate_split_environment_contract(config: AnalysisConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    splits = discover_splits(
        config.splits_root,
        project_root=config.project_root,
        tasks=config.paired_tasks,
        methods=tuple(ALL_METHODS),
    )
    for representation in ("ofm", "composition_fraction_v1"):
        for task in config.paired_tasks:
            selected = [
                split
                for split in splits
                if split.task_id == task and split.representation_id == representation
            ]
            method_counts = pd.Series([split.method_short for split in selected]).value_counts()
            expected = {
                "RandCV": 5,
                "Extra.": 1,
                "LOCO": 50,
                "SX-sgl": 1,
                "SX-cls": 1,
                "SY-sgl": 1,
                "SY-cls": 1,
            }
            observed = {method: int(method_counts.get(method, 0)) for method in expected}
            if observed != expected or len(selected) != 60:
                raise ValueError(
                    f"split contract failed for {task}/{representation}: {observed}"
                )
            rows.extend(
                {
                    "task_id": task,
                    "representation_id": representation,
                    "method_short": split.method_short,
                    "fold": split.fold,
                    "train_path": str(split.train_path),
                    "test_path": str(split.test_path),
                }
                for split in selected
            )
    inventory = pd.DataFrame.from_records(rows)
    if len(inventory) != 240:
        raise ValueError(f"expected 240 paired split environments, found {len(inventory)}")
    return inventory


def _rollback_published_composition_splits(
    published_paths: Sequence[Path],
    *,
    splits_root: Path,
    staging_root: Path,
    relocation_inventory: pd.DataFrame,
) -> None:
    staging_root.mkdir(parents=True, exist_ok=True)
    for destination in reversed(tuple(published_paths)):
        if destination.exists():
            source = staging_root / destination.relative_to(splits_root)
            source.parent.mkdir(parents=True, exist_ok=True)
            os.replace(destination, source)
    cache_rows = relocation_inventory[
        relocation_inventory["path"].astype(str).str.startswith("_representation_cache/")
    ]
    for relative in cache_rows["path"].astype(str):
        destination = splits_root / relative
        if destination.exists():
            source = staging_root / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            os.replace(destination, source)


def _write_schema_v3_bundle(
    config: AnalysisConfig,
    output_dir: Path,
    *,
    smoke: bool,
    migrate_legacy_layout: bool,
    force_model_runs: bool,
    relocation_inventory: pd.DataFrame | None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    for result_id in ("ofm", "composition", "comparison"):
        (output_dir / config.result_directories[result_id]).mkdir(parents=True, exist_ok=True)
    distances = _source_distances(
        config,
        smoke,
        migrate_legacy_layout=migrate_legacy_layout,
    )
    tables: dict[str, pd.DataFrame] = {}
    profiles: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    profile_correlations: dict[str, pd.DataFrame] = {}

    source_frames: dict[str, pd.DataFrame] = {}
    if smoke:
        composition, targets, identity, identity_metadata = _smoke_task_sources(config)
        folds = _smoke_evaluation_folds(config)
        composition_split_root = None
    else:
        source_frames, targets, identity, identity_metadata = _load_paired_source_identity(config)
        composition_split_root = (
            config.migration.legacy_composition_split_root
            if migrate_legacy_layout
            else config.splits_root
        )
        composition = _production_composition_matrix(
            config,
            len(identity),
            composition_split_root=composition_split_root,
        )
        folds = _production_evaluation_folds(
            config,
            source_frames,
            identity,
            composition_split_root=composition_split_root,
        )

    evaluation = _schema_v3_model_evaluation(
        config,
        folds,
        output_dir,
        smoke=smoke,
        migrate_legacy_layout=migrate_legacy_layout,
        force_model_runs=force_model_runs,
    )
    if len(evaluation.fold_metrics) != 64:
        raise ValueError(f"schema-v3 evaluation requires 64 folds, found {len(evaluation.fold_metrics)}")

    for profile_config in config.profiles:
        profile_id = profile_config.profile_id
        profile_dir = output_dir / config.result_directories[profile_id]
        profile_source = _select_profile_source_rows(distances, profile_config)
        fold_table, summary = compose_representation_profile(
            distances,
            _profile_spec(config, profile_config),
        )
        core_count = int(fold_table["method_short"].isin(CORE_METHODS).sum())
        if (
            len(fold_table) != 240
            or len(summary) != 70
            or fold_table["task_id"].nunique() != 10
            or core_count != 200
        ):
            raise ValueError(
                f"{profile_id} requires 240 folds, 70 summaries, 10 tasks, and 200 core rows"
            )
        matbench_loco = fold_table[
            fold_table["task_id"].isin(config.paired_tasks)
            & fold_table["method_short"].eq("LOCO")
        ].reset_index(drop=True)
        if len(matbench_loco) != 100 or matbench_loco["fold"].nunique() != 50:
            raise ValueError(f"{profile_id} must retain all 100 Matbench LOCO environments")
        profiles[profile_id] = (fold_table, summary)
        source_table = _profile_task_sources(
            profile_config,
            config.task_order,
            config.paired_tasks,
        )
        random_task_metrics = _filter_profile_model_table(
            evaluation.task_metrics,
            profile_config,
            protocol="RandomCV",
        )
        random_fold_metrics = _filter_profile_model_table(
            evaluation.fold_metrics,
            profile_config,
            protocol="RandomCV",
        )
        if len(random_task_metrics) != 10 or len(random_fold_metrics) != 50:
            raise ValueError(f"{profile_id} must contain 10 task and 50 RandomCV fold metrics")
        random_task_metrics = random_task_metrics.merge(
            summary[summary["method_short"].eq("Extra.")][
                ["task_id", "representation_id", "Rx"]
            ].rename(columns={"Rx": "extrapolation_rx"}),
            on=["task_id", "representation_id"],
            validate="one_to_one",
        )
        subsets = {
            "all_10": config.task_order,
            "alloy_8": tuple(task for task in config.task_order if task not in config.paired_tasks),
            "without_first_paired": tuple(
                task for task in config.task_order if task != config.paired_tasks[0]
            ),
            "elastic_pair": config.paired_tasks,
        }
        correlations = build_performance_correlation_table(
            evaluation.task_metrics,
            summary,
            subsets=subsets,
            replicates=50 if smoke else config.bootstrap_replicates,
            seed=config.seed,
        )
        fold_statistics = _task_cluster_fold_statistics(
            fold_table,
            profile_id,
            config.seed,
            50 if smoke else config.bootstrap_replicates,
        )
        profile_correlations[profile_id] = correlations
        profile_tables = {
            "split_distances.csv": profile_source,
            "fold_rx_ry.csv": fold_table,
            "severity_summary.csv": summary,
            "task_metrics.csv": random_task_metrics,
            "fold_metrics.csv": random_fold_metrics,
            "correlations.csv": correlations,
            "fold_relationship_statistics.csv": fold_statistics,
            "profile_task_sources.csv": source_table,
            "plot_source_data.csv": fold_table,
            "matbench_loco_folds.csv": matbench_loco,
        }
        for name, frame in profile_tables.items():
            atomic_write_csv(profile_dir / "csv" / name, frame)
            tables[f"{profile_id}/csv/{name}"] = frame
        label = "OFM" if profile_id == "ofm" else "Composition"
        plot_fold_profile(
            fold_table,
            profile_dir / "figures" / "rx_ry_all_protocols_raw.png",
            methods=ALL_METHODS,
            task_order=config.task_order,
            title=f"{label}: all split environments",
            expected_count=240,
            dpi=config.dpi,
        )
        plot_fold_profile(
            fold_table,
            profile_dir / "figures" / "rx_ry_core_protocols_raw.png",
            methods=CORE_METHODS,
            task_order=config.task_order,
            title=f"{label}: RandCV, Extrapolation, and LOCO folds",
            expected_count=200,
            dpi=config.dpi,
        )
        plot_matbench_loco_profile(
            matbench_loco,
            profile_dir / "figures" / "matbench_loco_folds_raw.png",
            task_order=config.paired_tasks,
            expected_count=100,
            dpi=config.dpi,
        )
        plot_performance_vs_extrapolation(
            random_task_metrics,
            correlations,
            profile_dir / "figures" / "rx_vs_random_cv_r2.png",
            metric="pooled_r2",
            connected_tasks=config.paired_tasks,
            label_offsets=config.performance_label_offsets["pooled_r2"],
            dpi=config.dpi,
        )
        plot_performance_vs_extrapolation(
            random_task_metrics,
            correlations,
            profile_dir / "figures" / "rx_vs_random_cv_nrmse.png",
            metric="pooled_nrmse",
            connected_tasks=config.paired_tasks,
            label_offsets=config.performance_label_offsets["pooled_nrmse"],
            dpi=config.dpi,
        )
        _write_profile_report(profile_dir, profile_id, summary, correlations)

    validate_profile_pair(profiles["composition"][0], profiles["ofm"][0])
    comparison_dir = output_dir / config.result_directories["comparison"]
    chemistry_dir = comparison_dir / "chemistry"
    severity_comparison = pd.concat(
        [summary for _folds, summary in profiles.values()], ignore_index=True
    )
    atomic_write_csv(comparison_dir / "csv" / "representation_severity.csv", severity_comparison)
    tables["comparison/csv/representation_severity.csv"] = severity_comparison
    loco_distribution = pd.concat(
        [
            folds_table[
                folds_table["task_id"].isin(config.paired_tasks)
                & folds_table["method_short"].eq("LOCO")
            ].assign(pairing_status="unpaired_representation_specific")
            for folds_table, _summary in profiles.values()
        ],
        ignore_index=True,
    )
    if len(loco_distribution) != 200:
        raise ValueError("comparison must retain 200 representation-specific Matbench LOCO rows")
    atomic_write_csv(
        comparison_dir / "csv" / "loco_distribution_by_representation.csv",
        loco_distribution,
    )
    tables["comparison/csv/loco_distribution_by_representation.csv"] = loco_distribution

    paired = validate_paired_predictions(
        evaluation.predictions[evaluation.predictions["task_id"].isin(config.paired_tasks)],
        ("composition_fraction_v1", "ofm"),
    )
    paired_statistics = paired_prediction_statistics(
        paired,
        replicates=50 if smoke else config.bootstrap_replicates,
        seed=config.seed,
    )
    extrapolation_metrics = evaluation.task_metrics[
        evaluation.task_metrics["task_id"].isin(config.paired_tasks)
        & evaluation.task_metrics["protocol"].eq("Extrapolation")
    ].reset_index(drop=True)
    for name, frame in {
        "paired_oof_predictions.csv": paired,
        "paired_oof_statistics.csv": paired_statistics,
        "extrapolation_metrics.csv": extrapolation_metrics,
    }.items():
        atomic_write_csv(comparison_dir / "csv" / name, frame)
        tables[f"comparison/csv/{name}"] = frame
    plot_representation_extra_comparison(
        severity_comparison,
        comparison_dir / "figures" / "extra_rx_representation_comparison_raw.png",
        task_order=config.paired_tasks,
        dpi=config.dpi,
    )
    plot_paired_metric_differences(
        paired_statistics,
        comparison_dir / "figures" / "paired_model_metric_differences_raw.png",
        dpi=config.dpi,
    )
    plot_loco_representation_distribution(
        loco_distribution,
        comparison_dir / "figures" / "loco_rx_distribution_by_representation_raw.png",
        task_order=config.paired_tasks,
        expected_count=200,
        dpi=config.dpi,
    )

    matrices = _canonical_paired_matrices(folds, identity, config.paired_tasks)
    if not smoke:
        matrix_values = matrices["composition_fraction_v1"].iloc[:, 1:].to_numpy(dtype=float)
        if not np.allclose(
            matrix_values,
            composition.to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError("canonical composition matrix differs from trace composition matrix")
    target_table = identity[["sample_id"]].copy()
    for task in config.paired_tasks:
        target_table[f"target__{task}"] = targets[task]
    membership_table = _fold_membership(folds)
    catalog = _feature_catalog(config, matrices, smoke=smoke)
    for profile_id, representation in _PROFILE_REPRESENTATIONS.items():
        profile_dir = output_dir / profile_id
        audit_dir = profile_dir / "feature_audit"
        paired_transformed = {
            key: value
            for key, value in evaluation.transformed_tests.items()
            if key[0] in config.paired_tasks and key[3] == representation
        }
        if paired_transformed:
            local_manifest = pd.read_csv(profile_dir / "model_training" / "model_manifest.csv")
            local_membership = membership_table[
                membership_table["task_id"].isin(config.paired_tasks)
                & membership_table["representation_id"].eq(representation)
            ].reset_index(drop=True)
            local_catalog = catalog[catalog["representation_id"].eq(representation)].reset_index(
                drop=True
            )
            audit = export_feature_audit(
                canonical_matrices={representation: matrices[representation]},
                transformed_tests=paired_transformed,
                target_table=target_table,
                fold_membership=local_membership,
                feature_catalog=local_catalog,
                model_manifest=local_manifest,
                output_dir=audit_dir,
            )
            tables[f"{profile_id}/feature_audit/feature_audit_index.csv"] = audit.index
        elif not (audit_dir / "feature_audit_index.csv").is_file():
            raise FileNotFoundError(f"cached feature audit is missing: {audit_dir}")

    identity_dir = comparison_dir / "identity"
    atomic_write_csv(identity_dir / "shared_sample_identity.csv", identity)
    atomic_write_json(identity_dir / "shared_identity_contract.json", identity_metadata)
    tables["comparison/identity/shared_sample_identity.csv"] = identity

    high_k = tail_membership(targets[config.paired_tasks[0]], config.high_tail_fraction)
    high_g = tail_membership(targets[config.paired_tasks[1]], config.high_tail_fraction)
    raw_groups = overlap_memberships(high_k, high_g)
    diversity_groups = {
        "High-K": raw_groups["high_a"],
        "High-G": raw_groups["high_b"],
        "K-only": raw_groups["a_only"],
        "G-only": raw_groups["b_only"],
        "both": raw_groups["both"],
        "neither": raw_groups["neither"],
    }
    characterization_groups = {"complete_database": np.ones(len(identity), dtype=bool), **diversity_groups}
    top20_membership = identity[["source_index", "sample_id"]].copy()
    top20_membership["target_k"] = targets[config.paired_tasks[0]]
    top20_membership["target_g"] = targets[config.paired_tasks[1]]
    top20_membership["high_k"] = high_k
    top20_membership["high_g"] = high_g
    top20_membership["overlap_group"] = np.select(
        [raw_groups["a_only"], raw_groups["b_only"], raw_groups["both"]],
        ["K-only", "G-only", "both"],
        default="neither",
    )
    if not smoke:
        counts = top20_membership["overlap_group"].value_counts().to_dict()
        expected_counts = {"both": 1605, "K-only": 592, "G-only": 592, "neither": 8198}
        if counts != expected_counts or int(high_k.sum()) != 2197 or int(high_g.sum()) != 2197:
            raise ValueError(f"canonical top-20% membership counts changed: {counts}")
    group_tables = characterize_composition_groups(
        composition,
        characterization_groups,
        sample_ids=identity["sample_id"],
    )
    enrichment = element_enrichment_vs_complement(
        composition,
        {"High-K": high_k, "High-G": high_g},
    )
    exclusive_elements = element_composition_contrast(
        composition,
        raw_groups["a_only"],
        raw_groups["b_only"],
        label_a="K-only",
        label_b="G-only",
    )
    diversity = database_null_diversity(
        composition,
        diversity_groups,
        replicates=30 if smoke else config.database_null_replicates,
        seed=config.seed,
        pair_draws=32 if smoke else config.diversity_pair_draws,
    )
    exclusive_diversity = exclusive_composition_contrasts(
        composition,
        high_k,
        high_g,
        bootstrap_replicates=50 if smoke else config.bootstrap_replicates,
        permutation_replicates=100 if smoke else config.permutation_replicates,
        pair_draws=32 if smoke else config.diversity_pair_draws,
        seed=config.seed,
    )
    mechanism = assess_directional_concentration(exclusive_diversity)
    chemistry_tables = {
        "top20_membership.csv": top20_membership,
        "element_frequency.csv": group_tables.element_frequency,
        "element_enrichment_vs_database.csv": enrichment,
        "exclusive_element_contrasts.csv": exclusive_elements,
        "chemical_system_frequency.csv": group_tables.chemical_system_frequency,
        "chemical_system_group_summary.csv": group_tables.group_summary,
        "per_material_chemical_system.csv": group_tables.per_material,
        "diversity_vs_database.csv": diversity.summary,
        "exclusive_diversity_contrasts.csv": exclusive_diversity,
    }
    for name, frame in chemistry_tables.items():
        atomic_write_csv(chemistry_dir / name, frame)
        tables[f"comparison/chemistry/{name}"] = frame
    atomic_write_parquet(
        chemistry_dir / "diversity_null_replicates.parquet",
        diversity.null_draws,
    )
    atomic_write_json(chemistry_dir / "mechanism_assessment.json", mechanism)
    plot_element_frequency_comparison(
        group_tables.element_frequency,
        comparison_dir / "figures" / "high_k_high_g_element_frequency.png",
        top_elements=config.chemistry_top_elements,
        dpi=config.dpi,
    )
    plot_chemical_system_comparison(
        group_tables.chemical_system_frequency,
        comparison_dir / "figures" / "high_k_high_g_chemical_systems.png",
        top_systems=config.chemistry_top_systems,
        dpi=config.dpi,
    )
    plot_diversity_vs_database(
        diversity.summary,
        comparison_dir / "figures" / "high_k_high_g_diversity_vs_database.png",
        dpi=config.dpi,
    )

    tail_memberships = tail_sensitivity_membership(targets, config.tail_fractions)
    tail_memberships.insert(
        2,
        "sample_id",
        identity.iloc[tail_memberships["sample_index"].to_numpy(dtype=int)]["sample_id"].to_numpy(),
    )
    tail_groups = {
        f"{task}__top_{int(round(100 * fraction)):02d}": tail_membership(target, fraction)
        for task, target in targets.items()
        for fraction in config.tail_fractions
    }
    tail_diversity = database_null_diversity(
        composition,
        tail_groups,
        replicates=30 if smoke else config.database_null_replicates,
        seed=config.seed,
        pair_draws=32 if smoke else config.diversity_pair_draws,
    )
    tail_severity = _tail_severity(
        matrices,
        targets,
        identity,
        profiles,
        config,
        smoke=smoke,
    )
    for name, frame in {
        "tail_membership.csv": tail_memberships,
        "tail_diversity_vs_database.csv": tail_diversity.summary,
        "tail_fraction_severity.csv": tail_severity,
    }.items():
        atomic_write_csv(comparison_dir / "csv" / name, frame)
        tables[f"comparison/csv/{name}"] = frame
    atomic_write_parquet(
        comparison_dir / "chemistry" / "tail_diversity_null_replicates.parquet",
        tail_diversity.null_draws,
    )

    descriptors = _structural_descriptors(config, identity, smoke=smoke)
    structural = overlap_aware_structural_contrasts(
        descriptors.drop(columns="sample_id"),
        high_k,
        high_g,
        bootstrap_replicates=50 if smoke else config.bootstrap_replicates,
        permutation_replicates=100 if smoke else config.permutation_replicates,
        seed=config.seed,
    )
    structural["group"] = structural["group"].replace(
        {"a_only": "K-only", "b_only": "G-only", "a_only_vs_b_only": "K-only_vs_G-only"}
    )
    atomic_write_csv(chemistry_dir / "structural_group_contrasts.csv", structural)
    atomic_write_csv(chemistry_dir / "structural_features.csv", descriptors)
    tables["comparison/chemistry/structural_group_contrasts.csv"] = structural
    tables["comparison/chemistry/structural_features.csv"] = descriptors
    _copy_supporting_sources(config, comparison_dir, smoke=smoke)

    claims = _claim_evidence(
        {key: value[1] for key, value in profiles.items()},
        profile_correlations,
        exclusive_diversity,
    )
    narrow = claims["claim_id"].eq("narrow_chemical_family")
    claims.loc[narrow, "status"] = mechanism["status"]
    atomic_write_csv(comparison_dir / "claim_evidence.csv", claims)
    atomic_write_json(
        comparison_dir / "claim_evidence.json",
        {"schema_version": 3, "claims": claims.to_dict(orient="records")},
    )
    tables["comparison/claim_evidence.csv"] = claims
    provenance = _source_provenance(
        config,
        comparison_dir,
        identity_metadata,
        smoke=smoke,
    )
    atomic_write_csv(comparison_dir / "source_provenance.csv", provenance)
    tables["comparison/source_provenance.csv"] = provenance
    if relocation_inventory is not None:
        atomic_write_csv(comparison_dir / "csv" / "split_relocation_inventory.csv", relocation_inventory)
        tables["comparison/csv/split_relocation_inventory.csv"] = relocation_inventory
    _write_report(
        comparison_dir,
        {key: value[1] for key, value in profiles.items()},
        profile_correlations,
        extrapolation_metrics,
        group_tables.element_frequency,
        group_tables.chemical_system_frequency,
        diversity.summary,
        exclusive_diversity,
        tail_severity,
        structural,
        claims,
    )

    def make_relative(value: Any) -> Any:
        if isinstance(value, Path):
            try:
                return value.resolve(strict=False).relative_to(config.project_root).as_posix()
            except ValueError:
                return value.as_posix()
        if isinstance(value, dict):
            return {key: make_relative(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [make_relative(item) for item in value]
        return value

    run_config = make_relative(asdict(config))
    run_config["project_root"] = "."
    run_config["output_dir"] = "."
    run_config["shared_identity_contract"] = identity_metadata
    run_config["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    run_config["smoke"] = smoke
    atomic_write_json(output_dir / "run_config.json", run_config)
    for profile_id in ("ofm", "composition"):
        atomic_write_json(
            output_dir / profile_id / "run_config.json",
            {**run_config, "bundle_scope": profile_id},
        )
    atomic_write_json(
        comparison_dir / "run_config.json",
        {**run_config, "bundle_scope": "comparison"},
    )
    _write_data_dictionary(output_dir, tables, identity_metadata)
    atomic_write_text(
        output_dir / "README.md",
        "# Elastic Modulus Rx schema-v3 results\n\n"
        "- `ofm/`: ten-task profile with Matbench K/G represented by OFM.\n"
        "- `composition/`: ten-task profile with Matbench K/G represented by element fractions.\n"
        "- `comparison/`: shared native models, paired model statistics, unpaired LOCO "
        "distributions, identity, and top-20% composition evidence.\n\n"
        "All Matbench split bundles are stored under `../ood_splits/`.\n",
    )

    shared_component = comparison_dir / "shared_native_model_runs"
    shared_manifest = build_manifest(
        shared_component,
        metadata={"partition_id": "shared_native", "model_count": 40},
        schema_version=3,
    )
    validate_manifest(shared_manifest, schema_version=3)
    shared_hash = sha256_file(shared_manifest)
    for profile_id in ("ofm", "composition"):
        profile_dir = output_dir / profile_id
        child_manifest = build_manifest(
            profile_dir,
            metadata={
                "bundle_id": profile_id,
                "task_count": 10,
                "fold_environment_count": 240,
                "core_environment_count": 200,
                "matbench_loco_count": 100,
                "local_model_count": 12,
                "shared_native_manifest": "../comparison/shared_native_model_runs/manifest.json",
                "shared_native_manifest_sha256": shared_hash,
            },
            schema_version=3,
        )
        validate_manifest(child_manifest, schema_version=3)
    comparison_manifest = build_manifest(
        comparison_dir,
        metadata={
            "bundle_id": "comparison",
            "shared_native_model_count": 40,
            "paired_task_count": 2,
            "loco_pairing_status": "unpaired_representation_specific",
            "mechanism_status": mechanism["status"],
        },
        schema_version=3,
    )
    validate_manifest(comparison_manifest, schema_version=3)

    forbidden = [
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in _FORBIDDEN_FIGURES
    ]
    log_figures = [path for path in output_dir.rglob("*.png") if "log" in path.stem.lower()]
    first_level_dirs = {path.name for path in output_dir.iterdir() if path.is_dir()}
    if forbidden or log_figures or first_level_dirs != {"ofm", "composition", "comparison"}:
        raise ValueError(
            f"schema-v3 output policy failed: forbidden={forbidden + log_figures}, "
            f"directories={first_level_dirs}"
        )
    manifest = build_manifest(
        output_dir,
        metadata={
            "analysis": "elastic_modulus_representation_comparison",
            "result_directories": ["ofm", "composition", "comparison"],
            "task_count": 10,
            "fold_environment_count_per_profile": 240,
            "core_environment_count_per_profile": 200,
            "matbench_loco_count_per_profile": 100,
            "model_partition_counts": _MODEL_PARTITION_COUNTS,
            "unique_model_count": 64,
            "shared_identity": identity_metadata,
            "smoke": smoke,
        },
        schema_version=3,
    )
    validate_manifest(manifest, schema_version=3)
    return output_dir


def _promote_force_rebuild(staging: Path, canonical: Path) -> Path:
    """Atomically replace a canonical generated bundle after a forced full rebuild."""

    staging = staging.resolve(strict=True)
    canonical = canonical.resolve(strict=True)
    backup = canonical.with_name(f".{canonical.name}_force_backup")
    if backup.exists():
        raise FileExistsError(f"forced-rebuild backup already exists: {backup}")
    os.replace(canonical, backup)
    try:
        os.replace(staging, canonical)
    except Exception:
        if backup.exists() and not canonical.exists():
            os.replace(backup, canonical)
        raise
    shutil.rmtree(backup)
    return canonical


def run_analysis(
    config: AnalysisConfig,
    *,
    smoke: bool = False,
    force_model_runs: bool = False,
    migrate_legacy_layout: bool = False,
) -> Path:
    """Build, optionally migrate, and validate the schema-v3 three-directory bundle."""

    if smoke and migrate_legacy_layout:
        raise ValueError("smoke and legacy migration cannot be combined")
    force_rebuild = force_model_runs and not smoke and not migrate_legacy_layout
    force_staging = config.output_dir.with_name(f".{config.output_dir.name}_force_staging")
    output_dir = (
        config.output_dir.with_name(f"{config.output_dir.name}_smoke")
        if smoke
        else config.migration.staging_root
        if migrate_legacy_layout
        else force_staging
        if force_rebuild
        else config.output_dir
    )
    split_stage = config.splits_root.with_name(".ood_splits_composition_v3_staging")
    relocation = None
    reuse_validated_staging = False
    if migrate_legacy_layout:
        if config.migration.archive_root.exists():
            raise FileExistsError(f"legacy archive already exists: {config.migration.archive_root}")
        if output_dir.exists():
            inventory_path = output_dir / "comparison" / "csv" / "split_relocation_inventory.csv"
            if not split_stage.is_dir() or not inventory_path.is_file():
                raise FileExistsError(f"incomplete schema-v3 output staging already exists: {output_dir}")
            validate_manifest(output_dir / "manifest.json", schema_version=3)
            validate_relocated_json_paths(
                split_stage,
                project_root=config.project_root,
                published_root=config.splits_root,
            )
            inventory = pd.read_csv(inventory_path)
            relocation = RelocationResult(
                inventory=inventory,
                hardlink_count=int(inventory["method"].eq("hardlink").sum()),
                copy_count=int(inventory["method"].eq("copy2").sum()),
                rewritten_json_count=int(inventory["method"].eq("rewritten_json").sum()),
            )
            reuse_validated_staging = True
        else:
            relocation = materialize_relocated_tree(
                config.migration.legacy_composition_split_root,
                split_stage,
                published_root=config.splits_root,
                project_root=config.project_root,
            )
            validate_relocated_json_paths(
                split_stage,
                project_root=config.project_root,
                published_root=config.splits_root,
            )
    elif force_rebuild:
        if output_dir.exists():
            raise FileExistsError(f"forced-rebuild staging already exists: {output_dir}")
        if not config.output_dir.is_dir():
            raise FileNotFoundError("forced rebuild requires an existing schema-v3 canonical bundle")
    elif not smoke and not output_dir.is_dir():
        raise FileNotFoundError(
            "canonical schema-v3 output does not exist; run once with --migrate-legacy-layout"
        )
    try:
        if not reuse_validated_staging:
            _write_schema_v3_bundle(
                config,
                output_dir,
                smoke=smoke,
                migrate_legacy_layout=migrate_legacy_layout,
                force_model_runs=force_model_runs,
                relocation_inventory=None if relocation is None else relocation.inventory,
            )
    except Exception:
        if migrate_legacy_layout:
            shutil.rmtree(output_dir, ignore_errors=True)
            shutil.rmtree(split_stage, ignore_errors=True)
        raise
    if force_rebuild:
        return _promote_force_rebuild(output_dir, config.output_dir)
    if not migrate_legacy_layout:
        return output_dir

    inventory = tree_inventory(
        {
            "elastic_modulus_rx_analysis": config.migration.legacy_elastic_root,
            "random_cv_rx_analysis": config.migration.legacy_random_cv_root,
        }
    )
    published: tuple[Path, ...] = ()
    try:
        published = publish_composition_split_stage(split_stage, config.splits_root)
        split_inventory = _validate_split_environment_contract(config)
        atomic_write_csv(
            output_dir / "comparison" / "csv" / "split_environment_inventory.csv",
            split_inventory,
        )
        # The root manifest must include the post-publication split inventory.
        build_manifest(
            output_dir / "comparison",
            metadata={
                "bundle_id": "comparison",
                "shared_native_model_count": 40,
                "paired_task_count": 2,
                "loco_pairing_status": "unpaired_representation_specific",
            },
            schema_version=3,
        )
        build_manifest(
            output_dir,
            metadata={
                "analysis": "elastic_modulus_representation_comparison",
                "result_directories": ["ofm", "composition", "comparison"],
                "task_count": 10,
                "fold_environment_count_per_profile": 240,
                "core_environment_count_per_profile": 200,
                "matbench_loco_count_per_profile": 100,
                "model_partition_counts": _MODEL_PARTITION_COUNTS,
                "unique_model_count": 64,
                "shared_identity": json.loads(
                    (output_dir / "comparison" / "identity" / "shared_identity_contract.json").read_text(
                        encoding="utf-8"
                    )
                ),
                "smoke": False,
            },
            schema_version=3,
        )
        validate_manifest(output_dir / "manifest.json", schema_version=3)
        archive = commit_legacy_archive(
            legacy_elastic_root=config.migration.legacy_elastic_root,
            legacy_random_cv_root=config.migration.legacy_random_cv_root,
            new_output_staging=output_dir,
            canonical_output_root=config.output_dir,
            archive_root=config.migration.archive_root,
            inventory=inventory,
        )
        if not archive.is_dir():
            raise AssertionError("legacy archive commit did not produce the archive root")
    except Exception:
        if published:
            _rollback_published_composition_splits(
                published,
                splits_root=config.splits_root,
                staging_root=split_stage,
                relocation_inventory=relocation.inventory,
            )
        raise
    validate_manifest(config.output_dir / "manifest.json", schema_version=3)
    return config.output_dir


def smoke_config(config: AnalysisConfig, output_dir: Path | None = None) -> AnalysisConfig:
    """Return a cheap deterministic smoke configuration."""

    return replace(
        config,
        output_dir=config.output_dir if output_dir is None else output_dir,
        bootstrap_replicates=50,
        permutation_replicates=100,
        database_null_replicates=30,
        diversity_pair_draws=32,
        inner_splits=2,
        model_candidates=({},),
    )
