"""Composition-only split generation and X/Y severity computation.

This module deliberately regenerates every split from the requested elemental-
fraction representation.  It does not accept, read, or copy a reference OFM
manifest.  The resulting manifests are compatible with :mod:`severity_map`, so
the same train-only preprocessing and exact-OT implementation used by the formal
severity map remains authoritative.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from data_processing import OODSplitConfig, PreparedFold, PreparedSplit, split_ood
from data_processing.representations import build_structure_representation
from scripts.data_processing.artifact_writer import (
    build_split_output_dir,
    write_split_bundle,
)
from scripts.elastic_modulus_rx_analysis.migration import normalize_json_paths
from severity_map.config import STRATEGY_TO_METHOD, method_for
from severity_map.distances import WSettings, split_distances
from severity_map.splits import SeveritySplit, discover_splits, load_frames
from severity_map.summary import build_severity_summary


PURE_STRATEGIES: tuple[str, ...] = (
    "random_cv_baseline",
    "target_extrapolation",
    "loco",
    "sparse_x_single",
    "sparse_x_cluster",
    "sparse_y_single",
    "sparse_y_cluster",
)
REPRESENTATION_ID = "composition_fraction_v1"
REPRESENTATION_KIND = "composition"


@dataclass(frozen=True, slots=True)
class CompositionTaskSpec:
    """Dataset-independent description of one structure-property task."""

    task_id: str
    alloy_type: str
    data_path: Path
    target_column: str
    structure_column: str = "structure"
    id_column: str = "ID"

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id must not be blank")
        if not self.alloy_type.strip():
            raise ValueError("alloy_type must not be blank")
        if not self.target_column.strip():
            raise ValueError("target_column must not be blank")
        if not self.structure_column.strip():
            raise ValueError("structure_column must not be blank")
        if not self.id_column.strip():
            raise ValueError("id_column must not be blank")


@dataclass(frozen=True, slots=True)
class CompositionSplitSettings:
    """Deterministic protocol shared by all regenerated composition splits."""

    random_state: int = 42
    strategies: tuple[str, ...] = PURE_STRATEGIES
    test_size: float = 0.2
    extrapolation_side: str = "low_to_high"
    random_cv_folds: int = 5
    loco_cluster_count: int = 50
    sparse_candidate_pool_size: int = 500
    sparse_cluster_count: int = 50
    sparse_samples_per_cluster: int = 1
    sparse_neighbors_per_seed: int = 5
    sparse_kde_bandwidth: float | None = None
    representation_id: str = REPRESENTATION_ID
    pca_components: int | None = 20
    w_settings: WSettings = field(
        default_factory=lambda: WSettings(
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
    )

    def __post_init__(self) -> None:
        unknown = sorted(set(self.strategies).difference(PURE_STRATEGIES))
        if unknown:
            raise ValueError(f"unsupported composition split strategies: {unknown}")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must not contain duplicates")
        if not self.strategies:
            raise ValueError("at least one split strategy is required")
        if not 0.0 < float(self.test_size) < 1.0:
            raise ValueError("test_size must be between zero and one")
        if self.extrapolation_side not in {"low_to_high", "high_to_low"}:
            raise ValueError("unsupported extrapolation_side")
        for name, value in (
            ("random_cv_folds", self.random_cv_folds),
            ("loco_cluster_count", self.loco_cluster_count),
            ("sparse_candidate_pool_size", self.sparse_candidate_pool_size),
            ("sparse_cluster_count", self.sparse_cluster_count),
            ("sparse_samples_per_cluster", self.sparse_samples_per_cluster),
            ("sparse_neighbors_per_seed", self.sparse_neighbors_per_seed),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.representation_id.strip():
            raise ValueError("representation_id must not be blank")


@dataclass(frozen=True, slots=True)
class CompositionSplitResult:
    """Persisted split inventory plus the authoritative task feature order."""

    output_root: Path
    manifest_paths: tuple[Path, ...]
    inventory: pd.DataFrame
    feature_columns: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class CompositionSeverityResult:
    """Fold-level distances and task/protocol-level normalized severities."""

    splits_root: Path
    split_distances: pd.DataFrame
    severity_summary: pd.DataFrame


@dataclass(frozen=True, slots=True)
class CompositionCoreResult:
    """Combined return value used by the analysis orchestrator."""

    splits: CompositionSplitResult
    severity: CompositionSeverityResult


def _load_task_frame(task: CompositionTaskSpec) -> pd.DataFrame:
    path = Path(task.data_path).resolve(strict=False)
    if not path.is_file():
        raise FileNotFoundError(f"task dataset does not exist: {path}")
    frame = pd.read_csv(path)
    missing = [
        column
        for column in (task.structure_column, task.target_column)
        if column not in frame.columns
    ]
    if missing:
        raise KeyError(f"{task.task_id} source dataset is missing columns: {missing}")
    if len(frame) < 2:
        raise ValueError(f"{task.task_id} needs at least two source rows")

    frame = frame.copy()
    if task.id_column not in frame.columns:
        frame.insert(
            0,
            task.id_column,
            [f"{task.alloy_type}-{index}" for index in range(len(frame))],
        )
    ids = frame[task.id_column]
    if ids.isna().any() or ids.astype("string").str.strip().eq("").any():
        raise ValueError(f"{task.task_id} contains missing or blank sample IDs")
    if ids.duplicated().any():
        duplicated = ids[ids.duplicated(keep=False)].astype(str).head(5).tolist()
        raise ValueError(f"{task.task_id} contains duplicate sample IDs: {duplicated}")

    target = pd.to_numeric(frame[task.target_column], errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError(f"{task.task_id} target contains missing or non-finite values")
    frame[task.target_column] = target

    structures = frame[task.structure_column].astype("string")
    if structures.isna().any() or structures.str.strip().eq("").any():
        raise ValueError(f"{task.task_id} contains missing or blank structure text")
    return frame


def _split_config(
    task: CompositionTaskSpec,
    settings: CompositionSplitSettings,
    strategy: str,
    cache_dir: Path,
) -> OODSplitConfig:
    return OODSplitConfig(
        strategy=strategy,
        target_col=task.target_column,
        random_state=int(settings.random_state),
        processing_cols=(),
        test_size=float(settings.test_size),
        extrapolation_side=settings.extrapolation_side,
        sparse_candidate_pool_size=int(settings.sparse_candidate_pool_size),
        sparse_cluster_count=int(settings.sparse_cluster_count),
        sparse_samples_per_cluster=int(settings.sparse_samples_per_cluster),
        sparse_kde_bandwidth=settings.sparse_kde_bandwidth,
        sparse_neighbors_per_seed=int(settings.sparse_neighbors_per_seed),
        loco_cluster_count=int(settings.loco_cluster_count),
        baseline_num_folds=int(settings.random_cv_folds),
        x_space_backend=REPRESENTATION_KIND,
        x_space_params={
            "structure_column": task.structure_column,
            "pca_components": settings.pca_components,
            "cache_dir": str(cache_dir),
        },
        enforce_cluster_options=False,
    )


def _method_params(
    strategy: str,
    settings: CompositionSplitSettings,
    task: CompositionTaskSpec,
) -> dict[str, object]:
    params: dict[str, object] = {
        "split_strategy": strategy,
        "representation": {
            "id": settings.representation_id,
            "backend": REPRESENTATION_KIND,
            "params": {
                "structure_column": task.structure_column,
                "pca_components": settings.pca_components,
            },
        },
    }
    if strategy == "random_cv_baseline":
        params["baseline_num_folds"] = int(settings.random_cv_folds)
    elif strategy == "loco":
        params["test_size"] = float(settings.test_size)
        params["loco_cluster_count"] = int(settings.loco_cluster_count)
    elif strategy == "target_extrapolation":
        params["test_size"] = float(settings.test_size)
        params["extrapolation_side"] = settings.extrapolation_side
    elif strategy.endswith("_single"):
        params.update(
            {
                "test_size": float(settings.test_size),
                "sparse_candidate_pool_size": int(settings.sparse_candidate_pool_size),
                "sparse_cluster_count": int(settings.sparse_cluster_count),
                "sparse_samples_per_cluster": int(settings.sparse_samples_per_cluster),
                "sparse_kde_bandwidth": settings.sparse_kde_bandwidth,
            }
        )
    elif strategy.endswith("_cluster"):
        params.update(
            {
                "test_size": float(settings.test_size),
                "sparse_candidate_pool_size": int(settings.sparse_candidate_pool_size),
                "sparse_cluster_count": int(settings.sparse_cluster_count),
                "sparse_neighbors_per_seed": int(settings.sparse_neighbors_per_seed),
            }
        )
    return params


def _iter_prepared_splits(
    result: PreparedSplit | list[PreparedFold],
) -> Iterable[tuple[str, PreparedSplit]]:
    if isinstance(result, list):
        for fold in result:
            yield f"fold_{fold.fold_index}", fold.split
    else:
        yield "single", result


def _validate_partition_ids(
    source_ids: Sequence[object],
    split: PreparedSplit,
    *,
    task_id: str,
    strategy: str,
    fold: str,
) -> None:
    source_set = set(source_ids)
    train_ids = split.train_df["ID"].tolist()
    test_ids = split.test_df["ID"].tolist()
    if len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{task_id}/{strategy}/{fold} contains duplicate split IDs")
    train_set = set(train_ids)
    test_set = set(test_ids)
    if train_set.intersection(test_set):
        raise ValueError(f"{task_id}/{strategy}/{fold} train/test IDs overlap")
    if train_set.union(test_set) != source_set:
        raise ValueError(f"{task_id}/{strategy}/{fold} does not cover the source IDs")


def _validate_trace_features(
    split: PreparedSplit,
    expected_features: tuple[str, ...],
    *,
    task_id: str,
    strategy: str,
    fold: str,
) -> None:
    if split.trace is None:
        raise ValueError(f"{task_id}/{strategy}/{fold} has no trace artifacts")
    declared = tuple(str(value) for value in split.summary["x_space_feature_columns"])
    if declared != expected_features:
        raise ValueError(
            f"{task_id}/{strategy}/{fold} composition feature order changed: "
            f"expected {expected_features}, found {declared}"
        )
    features = split.trace.x_space_features
    missing = [column for column in expected_features if column not in features.columns]
    if missing:
        raise KeyError(f"{task_id}/{strategy}/{fold} trace is missing features: {missing}")
    if list(features.loc[:, list(expected_features)].columns) != list(expected_features):
        raise ValueError(f"{task_id}/{strategy}/{fold} trace feature order is inconsistent")
    values = features.loc[:, list(expected_features)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{task_id}/{strategy}/{fold} trace contains non-finite features")
    if "ID" not in features.columns or features["ID"].duplicated().any():
        raise ValueError(f"{task_id}/{strategy}/{fold} trace IDs are absent or duplicated")


def validate_composition_split_result(
    source: pd.DataFrame,
    task: CompositionTaskSpec,
    strategy: str,
    result: PreparedSplit | list[PreparedFold],
    expected_features: tuple[str, ...],
) -> None:
    """Validate identities, fold coverage, finiteness, and feature order."""

    if task.id_column != "ID":
        raise ValueError("the persisted split contract currently requires id_column='ID'")
    source_ids = source[task.id_column].tolist()
    test_ids: list[object] = []
    for fold, split in _iter_prepared_splits(result):
        if list(split.train_df.columns) != list(source.columns):
            raise ValueError(f"{task.task_id}/{strategy}/{fold} train column order changed")
        if list(split.test_df.columns) != list(source.columns):
            raise ValueError(f"{task.task_id}/{strategy}/{fold} test column order changed")
        _validate_partition_ids(
            source_ids,
            split,
            task_id=task.task_id,
            strategy=strategy,
            fold=fold,
        )
        _validate_trace_features(
            split,
            expected_features,
            task_id=task.task_id,
            strategy=strategy,
            fold=fold,
        )
        targets = pd.concat(
            [split.train_df[task.target_column], split.test_df[task.target_column]],
            ignore_index=True,
        )
        if not np.isfinite(pd.to_numeric(targets, errors="coerce").to_numpy(dtype=float)).all():
            raise ValueError(f"{task.task_id}/{strategy}/{fold} contains non-finite targets")
        test_ids.extend(split.test_df[task.id_column].tolist())

    if strategy in {"random_cv_baseline", "loco"}:
        if Counter(test_ids) != Counter(source_ids):
            raise ValueError(
                f"{task.task_id}/{strategy} test folds must cover every source ID exactly once"
            )


def _inventory_records(
    task: CompositionTaskSpec,
    strategy: str,
    result: PreparedSplit | list[PreparedFold],
    manifest_path: Path,
    feature_count: int,
    representation_id: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for fold, split in _iter_prepared_splits(result):
        held_out = None
        if fold != "single" and isinstance(result, list):
            held_out = result[int(fold.removeprefix("fold_"))].held_out_cluster_id
        records.append(
            {
                "task_id": task.task_id,
                "alloy_type": task.alloy_type,
                "target": task.target_column,
                "strategy": strategy,
                "method_short": method_for(strategy),
                "fold": fold,
                "held_out_cluster_id": held_out,
                "train_n": int(len(split.train_df)),
                "test_n": int(len(split.test_df)),
                "feature_count": int(feature_count),
                "representation_id": representation_id,
                "manifest_path": str(manifest_path),
            }
        )
    return records


def generate_composition_splits(
    tasks: Sequence[CompositionTaskSpec],
    *,
    output_root: str | Path,
    project_root: str | Path | None = None,
    settings: CompositionSplitSettings | None = None,
) -> CompositionSplitResult:
    """Regenerate all requested strategies in an isolated split root.

    Existing strategy directories are rejected by the shared artifact writer;
    callers must choose a new output root instead of silently overwriting user
    artifacts.
    """

    resolved_settings = settings or CompositionSplitSettings()
    if not tasks:
        raise ValueError("at least one composition task is required")
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("composition task_id values must be unique")

    root = Path(output_root).resolve(strict=False)
    resolved_project_root = Path.cwd() if project_root is None else Path(project_root)
    resolved_project_root = resolved_project_root.resolve(strict=False)
    cache_dir = root / "_representation_cache"
    manifest_paths: list[Path] = []
    inventory_records: list[dict[str, object]] = []
    feature_columns_by_task: dict[str, tuple[str, ...]] = {}
    for task in tasks:
        source = _load_task_frame(task)
        representation = build_structure_representation(
            source,
            backend=REPRESENTATION_KIND,
            structure_column=task.structure_column,
            random_state=int(resolved_settings.random_state),
            pca_components=resolved_settings.pca_components,
            cache_dir=cache_dir,
        )
        expected_features = tuple(representation.feature_names)
        if not expected_features:
            raise ValueError(f"{task.task_id} composition representation has no features")
        values = np.asarray(representation.matrix, dtype=float)
        if values.shape != (len(source), len(expected_features)):
            raise ValueError(f"{task.task_id} composition representation shape is inconsistent")
        if not np.isfinite(values).all():
            raise ValueError(f"{task.task_id} composition representation is non-finite")
        feature_columns_by_task[task.task_id] = expected_features

        for strategy in resolved_settings.strategies:
            config = _split_config(task, resolved_settings, strategy, cache_dir)
            result = split_ood(source, config)
            validate_composition_split_result(
                source,
                task,
                strategy,
                result,
                expected_features,
            )
            output_dir = build_split_output_dir(
                root,
                task.alloy_type,
                str(Path(task.data_path).resolve(strict=False)),
                task.target_column,
                strategy,
                representation_id=resolved_settings.representation_id,
            )
            write_split_bundle(
                output_dir,
                result,
                alloy_type=task.alloy_type,
                data_file=str(Path(task.data_path).resolve(strict=False)),
                target_column=task.target_column,
                method_name=strategy,
                method_params=_method_params(strategy, resolved_settings, task),
                random_state=int(resolved_settings.random_state),
                representation_id=resolved_settings.representation_id,
                representation_kind=REPRESENTATION_KIND,
                task_id=task.task_id,
            )
            normalize_json_paths(output_dir, project_root=resolved_project_root)
            manifest_path = output_dir / "split_manifest.json"
            manifest_paths.append(manifest_path)
            inventory_records.extend(
                _inventory_records(
                    task,
                    strategy,
                    result,
                    manifest_path,
                    len(expected_features),
                    resolved_settings.representation_id,
                )
            )

    inventory = pd.DataFrame.from_records(inventory_records)
    expected_manifest_count = len(tasks) * len(resolved_settings.strategies)
    if len(manifest_paths) != expected_manifest_count:
        raise AssertionError(
            f"expected {expected_manifest_count} manifests, found {len(manifest_paths)}"
        )
    return CompositionSplitResult(
        output_root=root,
        manifest_paths=tuple(manifest_paths),
        inventory=inventory,
        feature_columns=feature_columns_by_task,
    )


def _validate_loaded_split(split: SeveritySplit, train: pd.DataFrame, test: pd.DataFrame) -> None:
    if "ID" not in train.columns or "ID" not in test.columns:
        raise KeyError(f"{split.key} is missing ID after feature alignment")
    if train["ID"].duplicated().any() or test["ID"].duplicated().any():
        raise ValueError(f"{split.key} contains duplicate train/test IDs")
    if set(train["ID"]).intersection(test["ID"]):
        raise ValueError(f"{split.key} train/test IDs overlap")
    if tuple(train.loc[:, list(split.feature_columns)].columns) != split.feature_columns:
        raise ValueError(f"{split.key} train feature order does not match its manifest")
    if tuple(test.loc[:, list(split.feature_columns)].columns) != split.feature_columns:
        raise ValueError(f"{split.key} test feature order does not match its manifest")
    for label, frame in (("train", train), ("test", test)):
        values = frame.loc[:, [*split.feature_columns, split.target]].apply(
            pd.to_numeric, errors="coerce"
        )
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{split.key} {label} contains non-finite features or targets")


def _distance_rows(
    split: SeveritySplit,
    settings: WSettings,
) -> list[dict[str, object]]:
    train, test = load_frames(split)
    _validate_loaded_split(split, train, test)
    distances = split_distances(
        train,
        test,
        feature_columns=split.feature_columns,
        target_column=split.target,
        settings=settings,
    )
    rows: list[dict[str, object]] = []
    for space in ("X-space", "Y-space"):
        distance = distances[space]
        if not np.isfinite(float(distance.distance)):
            raise ValueError(f"{split.key} produced a non-finite {space} distance")
        rows.append(
            {
                "task_key": split.task_key,
                "task_id": split.task_id,
                "alloy": split.alloy,
                "dataset": split.dataset,
                "target": split.target,
                "strategy": split.strategy,
                "method_short": split.method_short,
                "fold": split.fold,
                "space": space,
                "split_w": float(distance.distance),
                "train_n": int(distance.train_n),
                "test_n": int(distance.test_n),
                "dimension": int(distance.dimension),
                "representation_id": split.representation_id,
                "representation_kind": split.representation_kind,
                "embedding_model": split.embedding_model or "none",
                "status": "ok",
                "error": None,
            }
        )
    return rows


def compute_composition_severity(
    *,
    splits_root: str | Path,
    project_root: str | Path,
    task_ids: Sequence[str] | None = None,
    settings: CompositionSplitSettings | None = None,
) -> CompositionSeverityResult:
    """Compute exact-OT Wx/Wy and normalize each method by weighted RandCV W."""

    resolved_settings = settings or CompositionSplitSettings()
    selected_methods = [method_for(strategy) for strategy in resolved_settings.strategies]
    if "RandCV" not in selected_methods:
        raise ValueError("severity normalization requires random_cv_baseline")
    splits = discover_splits(
        splits_root,
        project_root=project_root,
        tasks=task_ids,
        methods=selected_methods,
    )
    if not splits:
        raise ValueError("no composition splits were discovered")
    if any(split.representation_id != resolved_settings.representation_id for split in splits):
        unexpected = sorted({split.representation_id for split in splits})
        raise ValueError(f"split root contains unexpected representations: {unexpected}")
    actual_tasks = {split.task_id for split in splits}
    if task_ids is not None and actual_tasks != set(task_ids):
        missing = sorted(set(task_ids).difference(actual_tasks))
        raise ValueError(f"composition severity is missing requested tasks: {missing}")

    by_task_features: dict[str, tuple[str, ...]] = {}
    records: list[dict[str, object]] = []
    for split in splits:
        expected = by_task_features.setdefault(split.task_id, split.feature_columns)
        if split.feature_columns != expected:
            raise ValueError(f"{split.task_id} feature order differs across split manifests")
        records.extend(_distance_rows(split, resolved_settings.w_settings))
    split_table = pd.DataFrame.from_records(records)

    expected_method_set = set(selected_methods)
    for task_id, task_rows in split_table.groupby("task_id", sort=False):
        actual_methods = set(task_rows["method_short"].astype(str))
        if actual_methods != expected_method_set:
            missing = sorted(expected_method_set.difference(actual_methods))
            raise ValueError(f"{task_id} severity is missing methods: {missing}")
        baseline = task_rows[task_rows["method_short"].eq("RandCV")]
        for space in ("X-space", "Y-space"):
            fold_count = baseline[baseline["space"].eq(space)]["fold"].nunique()
            if fold_count != int(resolved_settings.random_cv_folds):
                raise ValueError(
                    f"{task_id} RandCV {space} requires {resolved_settings.random_cv_folds} folds; "
                    f"found {fold_count}"
                )

    summary = build_severity_summary(split_table)
    if summary.empty:
        raise ValueError("composition severity summary is empty")
    ratio_values = summary[["Rx", "Ry"]].to_numpy(dtype=float)
    # A non-baseline method may legitimately have zero distance (for example,
    # a target-tail split whose composition distribution exactly matches its
    # complement).  Only the RandCV denominators must be strictly positive;
    # ``build_severity_summary`` enforces that invariant.
    if not np.isfinite(ratio_values).all() or (ratio_values < 0.0).any():
        raise ValueError("composition severity contains negative or non-finite ratios")
    baseline_ratios = summary[summary["method_short"].eq("RandCV")][["Rx", "Ry"]]
    if not np.allclose(baseline_ratios.to_numpy(dtype=float), 1.0):
        raise AssertionError("RandCV severity ratios must equal one")
    return CompositionSeverityResult(
        splits_root=Path(splits_root).resolve(strict=False),
        split_distances=split_table,
        severity_summary=summary,
    )


def run_composition_split_severity(
    tasks: Sequence[CompositionTaskSpec],
    *,
    output_root: str | Path,
    project_root: str | Path,
    settings: CompositionSplitSettings | None = None,
) -> CompositionCoreResult:
    """Regenerate composition splits and immediately compute normalized severity."""

    resolved_settings = settings or CompositionSplitSettings()
    generated = generate_composition_splits(
        tasks,
        output_root=output_root,
        project_root=project_root,
        settings=resolved_settings,
    )
    severity = compute_composition_severity(
        splits_root=generated.output_root,
        project_root=project_root,
        task_ids=[task.task_id for task in tasks],
        settings=resolved_settings,
    )
    return CompositionCoreResult(splits=generated, severity=severity)


def expected_fold_count(settings: CompositionSplitSettings | None = None) -> int:
    """Return the number of persisted train/test environments per task."""

    resolved = settings or CompositionSplitSettings()
    total = 0
    for strategy in resolved.strategies:
        if strategy == "random_cv_baseline":
            total += int(resolved.random_cv_folds)
        elif strategy == "loco":
            total += int(resolved.loco_cluster_count)
        else:
            total += 1
    return total


def validate_strategy_registry() -> None:
    """Fail early if the shared severity-map registry loses a required method."""

    missing = sorted(set(PURE_STRATEGIES).difference(STRATEGY_TO_METHOD))
    if missing:
        raise RuntimeError(f"severity-map registry is missing strategies: {missing}")
