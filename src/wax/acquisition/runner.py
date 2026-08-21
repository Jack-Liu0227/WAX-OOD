from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from scripts.ood_wax_analysis.splits import discover_split_jobs
from scripts.ood_wax_analysis.task_scope import job_task_id

from .ensemble import PredictionCommittee
from .manifests import (
    ManifestBundle,
    build_manifest_bundle,
    canonical_selection_rows,
    recompute_canonical_selection_rows,
)
from .models import TrainOnlyPreprocessor, ids_hash, stable_hash
from .policies import LabelVault, select_highest, uncertainty_scores, wax_distance
from .schema import (
    MODEL_COMPARISON_SCHEMA_VERSION,
    CsvResultStore,
    ModelComparisonConfig,
    atomic_json,
)
from .tuning import TuningResult, parameter_grid, tune_model_t0


def budget_targets(pool_size: int, fractions: Iterable[float]) -> tuple[int, ...]:
    targets = {
        0 if fraction == 0 else min(pool_size, int(math.ceil(pool_size * fraction)))
        for fraction in fractions
    }
    targets.add(0)
    return tuple(sorted(targets))


def _effective_max_workers(config: ModelComparisonConfig) -> int:
    raw = os.environ.get("WAX_ACQUISITION_MAX_WORKERS")
    workers = config.runtime.max_workers if raw is None else int(raw)
    if workers <= 0:
        raise ValueError("WAX_ACQUISITION_MAX_WORKERS must be positive")
    return workers


def _target_scale(y: np.ndarray) -> tuple[float, str]:
    values = np.asarray(y, dtype=float)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    iqr = float(q3 - q1)
    tolerance = np.finfo(float).eps * max(1.0, float(np.max(np.abs(values)))) * 32
    if iqr > tolerance:
        return iqr, "t0_iqr"
    standard_deviation = float(np.std(values, ddof=0))
    if standard_deviation > tolerance:
        return standard_deviation, "t0_standard_deviation_fallback"
    raise ValueError("T0 target IQR and standard deviation are both zero")


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(y_pred) - np.asarray(y_true)))))


def _local_support(evaluation_x: pd.DataFrame, train_x: pd.DataFrame) -> float:
    count = min(5, len(train_x))
    distances = cdist(evaluation_x.to_numpy(dtype=float), train_x.to_numpy(dtype=float))
    nearest = np.partition(distances, count - 1, axis=1)[:, :count]
    return float(np.mean(nearest))


@dataclass(slots=True)
class PreparedState:
    selected_ids: tuple[str, ...]
    train_raw_x: pd.DataFrame
    train_y: np.ndarray
    train_x: pd.DataFrame
    candidate_x: pd.DataFrame
    evaluation_x: pd.DataFrame
    randcv_x: pd.DataFrame
    preprocessor: TrainOnlyPreprocessor
    committee: PredictionCommittee


@dataclass(frozen=True, slots=True)
class ReferenceGeometry:
    preprocessor: TrainOnlyPreprocessor
    evaluation_x: pd.DataFrame
    randcv_x: pd.DataFrame
    scaler_hash: str


@dataclass(frozen=True, slots=True)
class Baselines:
    evaluation_mae: float
    randcv_mae: float
    ood_gap: float
    wx_evaluation_reference: float
    wx_randcv_reference: float


def _preprocessor(config: ModelComparisonConfig) -> TrainOnlyPreprocessor:
    return TrainOnlyPreprocessor(
        missing=config.preprocessing.missing,
        variance_floor_abs=config.preprocessing.variance_floor_abs,
        variance_floor_rel=config.preprocessing.variance_floor_rel,
    )


def _reference_geometry(bundle: ManifestBundle, config: ModelComparisonConfig) -> ReferenceGeometry:
    preprocessor = _preprocessor(config)
    preprocessor.fit(bundle.features(bundle.t0))
    metadata = dict(preprocessor.metadata)
    metadata["active_names"] = list(preprocessor.active_names)
    return ReferenceGeometry(
        preprocessor=preprocessor,
        evaluation_x=preprocessor.transform(bundle.features(bundle.evaluation)),
        randcv_x=preprocessor.transform(bundle.features(bundle.randcv)),
        scaler_hash=stable_hash(metadata),
    )


def _prepare_state(
    bundle: ManifestBundle,
    config: ModelComparisonConfig,
    *,
    model_name: str,
    params: Mapping[str, Any],
    selected_ids: list[str],
    selected_labels: pd.Series,
) -> PreparedState:
    if len(selected_ids) != len(set(selected_ids)) or not set(selected_ids).issubset(bundle.manifest.pool_ids):
        raise ValueError("selected IDs must be unique members of the acquisition pool")
    if set(selected_ids) & set(bundle.manifest.evaluation_ids):
        raise RuntimeError("evaluation IDs cannot enter training")
    t0_x = bundle.features(bundle.t0)
    selected_x = bundle.features(bundle.pool.loc[selected_ids]) if selected_ids else t0_x.iloc[:0]
    train_raw_x = pd.concat([t0_x, selected_x], axis=0)
    t0_y = bundle.target_values(bundle.t0, label="T0")
    if selected_ids:
        if list(map(str, selected_labels.index)) != list(map(str, selected_ids)):
            raise ValueError("revealed labels do not align with selected IDs")
        train_y = np.concatenate([t0_y, selected_labels.to_numpy(dtype=float)])
    else:
        train_y = t0_y
    remaining = [sample_id for sample_id in bundle.manifest.pool_ids if sample_id not in set(selected_ids)]
    preprocessor = _preprocessor(config)
    train_x = preprocessor.fit_transform(train_raw_x)
    candidate_x = preprocessor.transform(bundle.features(bundle.pool.loc[remaining]))
    evaluation_x = preprocessor.transform(bundle.features(bundle.evaluation))
    randcv_x = preprocessor.transform(bundle.features(bundle.randcv))
    committee = PredictionCommittee(
        model_name=model_name,
        params=dict(params),
        seeds=config.committee.seeds,
        thread_count=config.runtime.estimator_threads,
    ).fit(train_x.to_numpy(dtype=float), train_y)
    return PreparedState(
        tuple(selected_ids), train_raw_x, train_y, train_x, candidate_x,
        evaluation_x, randcv_x, preprocessor, committee,
    )


def _round_metrics(
    bundle: ManifestBundle,
    state: PreparedState,
    reference: ReferenceGeometry,
    config: ModelComparisonConfig,
    *,
    t0_scale: float,
    t0_scale_method: str,
    baselines: Baselines | None,
) -> tuple[dict[str, float | str], Baselines]:
    evaluation_y = bundle.target_values(bundle.evaluation, label="evaluation")
    randcv_y = bundle.target_values(bundle.randcv, label="RandCV")
    evaluation_prediction = state.committee.predict(state.evaluation_x.to_numpy(dtype=float))
    randcv_prediction = state.committee.predict(state.randcv_x.to_numpy(dtype=float))
    mae = _mae(evaluation_y, evaluation_prediction)
    rmse = _rmse(evaluation_y, evaluation_prediction)
    randcv_mae = _mae(randcv_y, randcv_prediction)
    degradation = mae / randcv_mae if randcv_mae > 0 else float("nan")
    gap = mae - randcv_mae
    reference_train_x = reference.preprocessor.transform(state.train_raw_x)
    wx_evaluation = wax_distance(reference_train_x, reference.evaluation_x, config.wax)
    wx_randcv = wax_distance(reference_train_x, reference.randcv_x, config.wax)
    local_support = _local_support(reference.evaluation_x, reference_train_x)
    if baselines is None:
        baselines = Baselines(mae, randcv_mae, gap, wx_evaluation, wx_randcv)
    tolerance = np.finfo(float).eps * max(1.0, abs(mae), abs(randcv_mae)) * 32
    if baselines.evaluation_mae <= tolerance:
        raise ValueError("budget-0 OOD evaluation MAE is too small for normalization")
    if baselines.randcv_mae <= tolerance:
        raise ValueError("budget-0 RandCV MAE is too small for normalization")
    relative_evaluation = mae / baselines.evaluation_mae
    relative_randcv = randcv_mae / baselines.randcv_mae
    gap_closure = 1.0 - gap / baselines.ood_gap if baselines.ood_gap > 0 else float("nan")
    if baselines.wx_evaluation_reference <= tolerance:
        raise ValueError("budget-0 OOD evaluation W_x is too small for closure")
    if baselines.wx_randcv_reference <= tolerance:
        raise ValueError("budget-0 RandCV W_x is too small for closure")
    wx_evaluation_closure = 1.0 - wx_evaluation / baselines.wx_evaluation_reference
    wx_randcv_closure = 1.0 - wx_randcv / baselines.wx_randcv_reference
    return {
        "mae": mae, "rmse": rmse, "randcv_mae": randcv_mae,
        "relative_mae": relative_evaluation,
        "relative_evaluation_mae": relative_evaluation,
        "relative_randcv_mae": relative_randcv,
        "t0_nmae": mae / t0_scale,
        "t0_scale": t0_scale, "t0_scale_method": t0_scale_method,
        "ood_degradation_ratio": degradation, "ood_gap": gap,
        "ood_gap_closure": gap_closure,
        "wx_evaluation_reference": wx_evaluation,
        "wx_evaluation_closure": wx_evaluation_closure,
        "wx_randcv_reference": wx_randcv,
        "wx_randcv_closure": wx_randcv_closure,
        # Backward-compatible aliases retain their historical OOD meaning.
        "wx_reference": wx_evaluation,
        "wx_closure": wx_evaluation_closure,
        "local_support_reference": local_support,
    }, baselines


def _trajectory_id(
    bundle: ManifestBundle,
    model_name: str,
    policy: str,
    acquisition_seed: int,
    committee_hash: str,
) -> str:
    return stable_hash(
        {
            "schema_version": MODEL_COMPARISON_SCHEMA_VERSION,
            "manifest_id": bundle.manifest.manifest_id,
            "model_name": model_name, "policy": policy,
            "acquisition_seed": int(acquisition_seed), "committee_hash": committee_hash,
        }
    )


def _long_metric_rows(common: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    definitions = (
        ("mae", "ood_evaluation", "mae", "lower"),
        ("rmse", "ood_evaluation", "rmse", "lower"),
        ("relative_evaluation_mae", "ood_evaluation", "relative_mae", "lower"),
        ("randcv_mae", "randcv_test", "mae", "lower"),
        ("relative_randcv_mae", "randcv_test", "relative_mae", "lower"),
        ("t0_nmae", "ood_evaluation", "t0_nmae", "lower"),
        ("ood_degradation_ratio", "paired", "ood_degradation_ratio", "lower"),
        ("ood_gap", "paired", "ood_gap", "lower"),
        ("ood_gap_closure", "paired", "ood_gap_closure", "higher"),
        ("wx_evaluation_reference", "ood_support", "wx_reference", "lower"),
        ("wx_evaluation_closure", "ood_support", "wx_closure", "higher"),
        ("wx_randcv_reference", "randcv_support", "wx_reference", "lower"),
        ("wx_randcv_closure", "randcv_support", "wx_closure", "higher"),
        ("wx_reference", "support", "wx_reference", "lower"),
        ("wx_closure", "support", "wx_closure", "higher"),
        ("local_support_reference", "support", "local_support_reference", "lower"),
    )
    sizes = {
        "ood_evaluation": int(common["evaluation_size"]),
        "randcv_test": int(common["randcv_size"]),
        "paired": min(int(common["evaluation_size"]), int(common["randcv_size"])),
        "ood_support": int(common["evaluation_size"]),
        "randcv_support": int(common["randcv_size"]),
        "support": int(common["evaluation_size"]),
    }
    rows = []
    for source_metric, split, metric, direction in definitions:
        rows.append(
            {
                **{key: common[key] for key in [
                    "trajectory_id", "manifest_id", "task_id", "loco_cluster",
                    "partition_seed", "model_name", "policy", "acquisition_seed",
                    "round", "budget_count", "budget_fraction",
                ]},
                "evaluation_split": split, "metric": metric,
                "value": float(metrics[source_metric]), "n_samples": sizes[split],
                "direction": direction,
            }
        )
    return rows


def _store_round(
    store: CsvResultStore,
    bundle: ManifestBundle,
    state: PreparedState,
    reference: ReferenceGeometry,
    *,
    trajectory_id: str,
    model_name: str,
    policy: str,
    acquisition_seed: int,
    round_index: int,
    budget_count: int,
    metrics: Mapping[str, Any],
    selected_batch: list[str],
    status: str,
) -> None:
    manifest = bundle.manifest
    pool_size = len(manifest.pool_ids)
    common = {
        "trajectory_id": trajectory_id, "manifest_id": manifest.manifest_id,
        "task_id": manifest.task_id, "alloy": manifest.alloy, "target": manifest.target,
        "loco_cluster": manifest.loco_cluster, "partition_seed": manifest.partition_seed,
        "model_name": model_name, "policy": policy, "acquisition_seed": acquisition_seed,
        "round": round_index, "budget_count": budget_count,
        "budget_fraction": budget_count / pool_size,
        "pool_size_initial": pool_size, "train_size": len(state.train_x),
        "evaluation_size": len(bundle.evaluation), "randcv_size": len(bundle.randcv),
        **metrics,
        "preprocess_fit_ids_hash": str(state.preprocessor.metadata["fit_ids_hash"]),
        "reference_scaler_hash": reference.scaler_hash,
        "model_parameter_hash": state.committee.parameter_hash,
        "committee_hash": state.committee.committee_hash,
        "selected_batch_ids": json.dumps(selected_batch, separators=(",", ":")),
        "selected_ids_hash": ids_hash(state.selected_ids), "status": status,
    }
    store.upsert("model_acquisition_runs", [common])
    store.upsert("model_metric_summary", _long_metric_rows(common, metrics))


def _canonical_batch(
    canonical: pd.DataFrame,
    *,
    manifest_id: str,
    policy: str,
    acquisition_seed: int,
    target_budget: int,
) -> pd.DataFrame:
    selected = canonical[
        canonical["manifest_id"].eq(manifest_id)
        & canonical["policy"].eq(policy)
        & canonical["acquisition_seed"].eq(acquisition_seed)
        & canonical["budget_count"].eq(target_budget)
    ].copy()
    selected["sample_id"] = selected["sample_id"].astype(str)
    selected = selected.sort_values(["selection_rank", "sample_id"])
    if selected.empty:
        raise RuntimeError(
            f"canonical selection missing: manifest={manifest_id}, policy={policy}, "
            f"seed={acquisition_seed}, budget={target_budget}"
        )
    return selected


def _selection_event_rows(
    bundle: ManifestBundle,
    *,
    trajectory_id: str,
    model_name: str,
    policy: str,
    acquisition_seed: int,
    round_index: int,
    budget_before: int,
    budget_count: int,
    selected: list[str],
    scores: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for rank, sample_id in enumerate(selected, start=1):
        score = scores.loc[sample_id]
        rows.append(
            {
                "trajectory_id": trajectory_id, "manifest_id": bundle.manifest.manifest_id,
                "task_id": bundle.manifest.task_id, "loco_cluster": bundle.manifest.loco_cluster,
                "partition_seed": bundle.manifest.partition_seed, "model_name": model_name,
                "policy": policy, "acquisition_seed": acquisition_seed, "round": round_index,
                "budget_before": budget_before, "budget_count": budget_count,
                "selection_rank": rank, "sample_id": sample_id, "score": float(score["score"]),
                "score_definition": str(score["score_definition"]),
                "wax_raw_relevance": float(score["wax_raw_relevance"]),
                "wax_share": float(score["wax_share"]), "wax_intensity": float(score["wax_intensity"]),
                "prediction_sd": float(score["prediction_sd"]), "revealed_after_selection": True,
            }
        )
    return rows


def _run_trajectory(
    bundle: ManifestBundle,
    config: ModelComparisonConfig,
    store: CsvResultStore,
    canonical: pd.DataFrame,
    tuning: TuningResult,
    reference: ReferenceGeometry,
    shared_budget0_state: PreparedState,
    shared_budget0_metrics: Mapping[str, Any],
    shared_baselines: Baselines,
    *,
    policy: str,
    acquisition_seed: int,
) -> str:
    trajectory_id = _trajectory_id(
        bundle, tuning.model_name, policy, acquisition_seed, shared_budget0_state.committee.committee_hash
    )
    checkpoint = store.load_checkpoint(trajectory_id) if config.runtime.resume else None
    if checkpoint and checkpoint.get("status") == "complete":
        return "skipped_complete"
    targets = budget_targets(len(bundle.pool), config.budgets.fractions)
    pool_labels = pd.to_numeric(bundle.pool[bundle.manifest.target], errors="coerce")
    pool_labels.index = pool_labels.index.astype(str)
    vault = LabelVault(pool_labels)
    selected_ids = list(map(str, checkpoint.get("selected_ids", []))) if checkpoint else []
    revealed = vault.reveal(selected_ids, policy=policy, round_index=0) if selected_ids else pd.Series(dtype=float)
    revealed = revealed.reindex(selected_ids)
    completed_budget = int(checkpoint.get("completed_budget", 0)) if checkpoint else 0
    if completed_budget not in targets or len(selected_ids) != completed_budget:
        raise ValueError("trajectory checkpoint budget and selected IDs are inconsistent")
    baselines = shared_baselines
    if checkpoint is None:
        final = len(targets) == 1
        _store_round(
            store, bundle, shared_budget0_state, reference,
            trajectory_id=trajectory_id, model_name=tuning.model_name, policy=policy,
            acquisition_seed=acquisition_seed, round_index=0, budget_count=0,
            metrics=shared_budget0_metrics, selected_batch=[],
            status="complete" if final else "round_complete",
        )
        store.save_checkpoint(
            trajectory_id,
            {"status": "complete" if final else "active", "completed_budget": 0,
             "round": 0, "selected_ids": [], "label_access_log": []},
        )
        if final:
            return "complete"

    if completed_budget == 0:
        state = shared_budget0_state
    else:
        state = _prepare_state(
            bundle, config, model_name=tuning.model_name, params=tuning.best_params,
            selected_ids=selected_ids, selected_labels=revealed,
        )
    round_index = targets.index(completed_budget)
    t0_y = bundle.target_values(bundle.t0, label="T0")
    t0_scale, t0_scale_method = _target_scale(t0_y)
    for target_budget in targets[round_index + 1 :]:
        next_round = targets.index(target_budget)
        count = target_budget - len(selected_ids)
        if policy == "uncertainty":
            scores = uncertainty_scores(state.committee, state.candidate_x)
            selected_batch = select_highest(
                scores, count, acquisition_seed=acquisition_seed, round_index=next_round
            )
        else:
            batch = _canonical_batch(
                canonical, manifest_id=bundle.manifest.manifest_id, policy=policy,
                acquisition_seed=acquisition_seed, target_budget=target_budget,
            )
            selected_batch = list(map(str, batch["sample_id"]))
            if len(selected_batch) != count:
                raise RuntimeError(f"canonical batch has {len(selected_batch)} samples, expected {count}")
            scores = batch.set_index("sample_id")[
                ["score", "score_definition", "wax_raw_relevance", "wax_share", "wax_intensity"]
            ].copy()
            scores["prediction_sd"] = np.nan
        if not set(selected_batch).issubset(state.candidate_x.index):
            raise RuntimeError("policy selected IDs outside the current candidate pool")
        store.upsert(
            "model_selection_events",
            _selection_event_rows(
                bundle, trajectory_id=trajectory_id, model_name=tuning.model_name,
                policy=policy, acquisition_seed=acquisition_seed, round_index=next_round,
                budget_before=len(selected_ids), budget_count=target_budget,
                selected=selected_batch, scores=scores,
            ),
        )
        newly_revealed = vault.reveal(selected_batch, policy=policy, round_index=next_round)
        selected_ids.extend(selected_batch)
        revealed = pd.concat([revealed, newly_revealed]).reindex(selected_ids)
        state = _prepare_state(
            bundle, config, model_name=tuning.model_name, params=tuning.best_params,
            selected_ids=selected_ids, selected_labels=revealed,
        )
        metrics, _ = _round_metrics(
            bundle, state, reference, config, t0_scale=t0_scale,
            t0_scale_method=t0_scale_method, baselines=baselines,
        )
        final = target_budget == targets[-1]
        _store_round(
            store, bundle, state, reference, trajectory_id=trajectory_id,
            model_name=tuning.model_name, policy=policy, acquisition_seed=acquisition_seed,
            round_index=next_round, budget_count=target_budget, metrics=metrics,
            selected_batch=selected_batch, status="complete" if final else "round_complete",
        )
        store.save_checkpoint(
            trajectory_id,
            {"status": "complete" if final else "active", "completed_budget": target_budget,
             "round": next_round, "selected_ids": selected_ids,
             "label_access_log": vault.access_log},
        )
    return "complete"


def _block_trajectories(config: ModelComparisonConfig) -> list[tuple[str, int]]:
    return [
        ("uncertainty", config.seeds.acquisition_seed),
        ("wax_contribution", config.seeds.acquisition_seed),
        *[("random", seed) for seed in config.seeds.random_acquisition_seeds],
    ]


def _run_model_block(
    bundle: ManifestBundle,
    config: ModelComparisonConfig,
    store: CsvResultStore,
    canonical: pd.DataFrame,
    tuning: TuningResult,
) -> dict[str, int]:
    params = tuning.best_params
    committee_hash = PredictionCommittee(
        tuning.model_name, params, config.committee.seeds, config.runtime.estimator_threads
    ).committee_hash
    trajectories = _block_trajectories(config)
    ids = [
        _trajectory_id(bundle, tuning.model_name, policy, seed, committee_hash)
        for policy, seed in trajectories
    ]
    if config.runtime.resume and all(
        (checkpoint := store.load_checkpoint(trajectory_id))
        and checkpoint.get("status") == "complete"
        for trajectory_id in ids
    ):
        return {"complete": 0, "skipped": len(ids)}
    reference = _reference_geometry(bundle, config)
    empty_labels = pd.Series(dtype=float)
    budget0 = _prepare_state(
        bundle, config, model_name=tuning.model_name, params=params,
        selected_ids=[], selected_labels=empty_labels,
    )
    t0_scale, t0_scale_method = _target_scale(bundle.target_values(bundle.t0, label="T0"))
    budget0_metrics, baselines = _round_metrics(
        bundle, budget0, reference, config, t0_scale=t0_scale,
        t0_scale_method=t0_scale_method, baselines=None,
    )
    summary = {"complete": 0, "skipped": 0}
    for policy, acquisition_seed in trajectories:
        status = _run_trajectory(
            bundle, config, store, canonical, tuning, reference, budget0,
            budget0_metrics, baselines, policy=policy, acquisition_seed=acquisition_seed,
        )
        summary["skipped" if status == "skipped_complete" else "complete"] += 1
    return summary


def discover_bundles(config: ModelComparisonConfig) -> list[ManifestBundle]:
    jobs = discover_split_jobs(
        config.splits_root, project_root=config.project_root, modes=["pure_ood"],
        strategies=["loco"], folds=config.folds,
    )
    selected = []
    task_set = set(config.task_ids)
    for job in jobs:
        try:
            if job_task_id(job) in task_set:
                selected.append(job)
        except ValueError:
            continue
    selected.sort(key=lambda job: (job_task_id(job), int(job.fold_index or 0)))
    if len(selected) != len(config.task_ids) * len(config.folds):
        raise RuntimeError(f"expected 40 task-fold jobs, found {len(selected)}")
    bundles = [
        build_manifest_bundle(job, config.partition, partition_seed)
        for job in selected
        for partition_seed in config.partition.partition_seeds
    ]
    if len(bundles) != 120 or len({bundle.manifest.manifest_id for bundle in bundles}) != 120:
        raise RuntimeError("formal experiment requires 120 unique acquisition manifests")
    return bundles


def _tuning_units(bundles: list[ManifestBundle], config: ModelComparisonConfig) -> list[tuple[ManifestBundle, str]]:
    representatives: dict[tuple[str, int], ManifestBundle] = {}
    for bundle in bundles:
        key = (bundle.manifest.task_id, bundle.manifest.loco_cluster)
        existing = representatives.setdefault(key, bundle)
        if tuple(existing.manifest.t0_ids) != tuple(bundle.manifest.t0_ids):
            raise RuntimeError("partition seed unexpectedly changed T0")
    return [(representatives[key], model) for key in sorted(representatives) for model in config.models]


def tune_all_models(
    bundles: list[ManifestBundle], config: ModelComparisonConfig, store: CsvResultStore
) -> dict[tuple[str, int, str], TuningResult]:
    cache_dir = config.output_dir / "tuning_cache"
    results: dict[tuple[str, int, str], TuningResult] = {}
    units = _tuning_units(bundles, config)
    def tune(unit: tuple[ManifestBundle, str]) -> TuningResult:
        bundle, model_name = unit
        return tune_model_t0(
            task_id=bundle.manifest.task_id, loco_cluster=bundle.manifest.loco_cluster,
            model_name=model_name, x=bundle.features(bundle.t0),
            y=bundle.target_values(bundle.t0, label="T0"), target_name=bundle.manifest.target,
            cache_dir=cache_dir, thread_count=config.runtime.estimator_threads,
            missing=config.preprocessing.missing,
            variance_floor_abs=config.preprocessing.variance_floor_abs,
            variance_floor_rel=config.preprocessing.variance_floor_rel,
        )
    with ThreadPoolExecutor(max_workers=_effective_max_workers(config)) as executor:
        futures = {executor.submit(tune, unit): unit for unit in units}
        for future in as_completed(futures):
            result = future.result()
            key = (result.task_id, result.loco_cluster, result.model_name)
            results[key] = result
            store.upsert("model_tuning", [result.record()])
    if len(results) != 200:
        raise RuntimeError(f"formal tuning requires 200 task-fold-model results, found {len(results)}")
    return results


def _environment(config: ModelComparisonConfig) -> dict[str, Any]:
    packages = {}
    for name in ["alloy-wax", "numpy", "pandas", "scikit-learn", "scipy", "POT", "xgboost", "lightgbm", "catboost"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    completed = subprocess.run(
        ["git", "status", "--short"], cwd=config.project_root,
        capture_output=True, text=True, check=False,
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "packages": packages,
        "git_dirty": bool(completed.stdout.strip()), "git_status": completed.stdout.strip(),
    }


def _failure_row(bundle: ManifestBundle, model_name: str, error: BaseException, attempt: int) -> dict[str, Any]:
    payload = {
        "manifest_id": bundle.manifest.manifest_id, "model_name": model_name,
        "error_type": type(error).__name__, "message": str(error), "attempt": attempt,
    }
    return {
        "failure_id": stable_hash(payload), "trajectory_id": "block",
        "manifest_id": bundle.manifest.manifest_id, "task_id": bundle.manifest.task_id,
        "loco_cluster": bundle.manifest.loco_cluster,
        "partition_seed": bundle.manifest.partition_seed, "model_name": model_name,
        "policy": "block", "acquisition_seed": -1, "round": -1,
        "error_type": type(error).__name__, "message": str(error),
        "traceback": traceback.format_exc(), "attempt": attempt, "retryable": False,
    }


def _canonical_rows_for_config(
    config: ModelComparisonConfig,
    bundles: list[ManifestBundle],
) -> list[dict[str, Any]]:
    if config.canonical_selection_mode == "historical":
        assert config.historical_selection_source is not None
        return canonical_selection_rows(config.historical_selection_source, bundles)

    current = recompute_canonical_selection_rows(bundles, config)
    if config.historical_selection_source is None:
        return current
    if not config.historical_selection_source.is_file():
        raise FileNotFoundError(
            "configured historical selection audit source does not exist: "
            f"{config.historical_selection_source}"
        )
    historical = canonical_selection_rows(config.historical_selection_source, bundles)
    identity = (
        "manifest_id",
        "policy",
        "acquisition_seed",
        "round",
        "selection_rank",
        "sample_id",
    )
    current_ids = {
        tuple(str(row[key]) for key in identity)
        for row in current
    }
    historical_ids = {
        tuple(str(row[key]) for key in identity)
        for row in historical
    }
    if current_ids != historical_ids:
        raise RuntimeError("recomputed canonical selections differ from historical audit")
    return current


def run_model_comparison(config: ModelComparisonConfig, *, tune_only: bool = False) -> Path:
    if not config.splits_root.is_dir():
        raise FileNotFoundError(f"split root does not exist: {config.splits_root}")
    store = CsvResultStore(config, _environment(config))
    bundles = discover_bundles(config)
    canonical_rows = _canonical_rows_for_config(config, bundles)
    store.upsert("canonical_selection_manifest", canonical_rows)
    canonical = pd.read_csv(
        store.path("canonical_selection_manifest"),
        dtype={"canonical_id": str, "manifest_id": str, "sample_id": str, "source_run_id": str},
    )
    tuning = tune_all_models(bundles, config, store)
    if tune_only:
        return config.output_dir
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(), "block_count": len(bundles) * len(config.models),
        "expected_trajectory_count": config.expected_trajectory_count,
        "effective_max_workers": _effective_max_workers(config),
        "complete_count": 0, "skipped_count": 0, "failure_count": 0,
    }
    def run_block(unit: tuple[ManifestBundle, str]) -> dict[str, int]:
        bundle, model_name = unit
        result = tuning[(bundle.manifest.task_id, bundle.manifest.loco_cluster, model_name)]
        last_error: BaseException | None = None
        for attempt in range(config.runtime.max_retries + 1):
            try:
                return _run_model_block(bundle, config, store, canonical, result)
            except Exception as error:  # retry the idempotent block before recording a final failure
                last_error = error
        assert last_error is not None
        store.upsert("failure_log", [_failure_row(bundle, model_name, last_error, config.runtime.max_retries + 1)])
        if config.runtime.fail_fast:
            raise last_error
        return {"complete": 0, "skipped": 0, "failed": 5}
    units = [(bundle, model_name) for bundle in bundles for model_name in config.models]
    with ThreadPoolExecutor(max_workers=_effective_max_workers(config)) as executor:
        futures = {executor.submit(run_block, unit): unit for unit in units}
        for future in as_completed(futures):
            result = future.result()
            summary["complete_count"] += result.get("complete", 0)
            summary["skipped_count"] += result.get("skipped", 0)
            summary["failure_count"] += result.get("failed", 0)
    summary["completed_at"] = datetime.now(timezone.utc).isoformat()
    summary["config_hash"] = config.config_hash
    atomic_json(config.output_dir / "workflow_summary.json", summary)
    return config.output_dir


def validate_model_comparison(config: ModelComparisonConfig) -> dict[str, Any]:
    root = config.output_dir
    failures = pd.read_csv(root / "failure_log.csv")
    runs = pd.read_csv(root / "model_acquisition_runs.csv")
    events = pd.read_csv(root / "model_selection_events.csv")
    tuning = pd.read_csv(root / "model_tuning.csv")
    bundles = discover_bundles(config)
    bundles_by_manifest = {bundle.manifest.manifest_id: bundle for bundle in bundles}
    trajectories = runs.groupby("trajectory_id", dropna=False)
    problems: list[str] = []
    if not failures.empty:
        problems.append(f"failure_log contains {len(failures)} rows")
    if runs["trajectory_id"].nunique() != config.expected_trajectory_count:
        problems.append(
            f"trajectory count is {runs['trajectory_id'].nunique()}, expected {config.expected_trajectory_count}"
        )
    if len(tuning) != 200:
        problems.append(f"tuning row count is {len(tuning)}, expected 200")
    if not trajectories["status"].apply(lambda values: values.iloc[-1] == "complete").all():
        problems.append("one or more trajectories are incomplete")
    expected_manifests = set(bundles_by_manifest)
    observed_manifests = set(runs["manifest_id"].astype(str))
    if observed_manifests != expected_manifests:
        problems.append("run table manifest IDs do not match the fixed acquisition manifests")
    else:
        incomplete_budgets = []
        invalid_sizes = []
        for trajectory_id, group in trajectories:
            manifest_id = str(group["manifest_id"].iloc[0])
            bundle = bundles_by_manifest[manifest_id]
            expected_budgets = set(
                budget_targets(len(bundle.pool), config.budgets.fractions)
            )
            observed_budgets = set(group["budget_count"].astype(int))
            if observed_budgets != expected_budgets:
                incomplete_budgets.append(str(trajectory_id))
            if (
                group["evaluation_size"].nunique() != 1
                or int(group["evaluation_size"].iloc[0]) != len(bundle.evaluation)
                or group["randcv_size"].nunique() != 1
                or int(group["randcv_size"].iloc[0]) != len(bundle.randcv)
            ):
                invalid_sizes.append(str(trajectory_id))
        if incomplete_budgets:
            problems.append(
                f"{len(incomplete_budgets)} trajectories do not contain every budget state"
            )
        if invalid_sizes:
            problems.append(
                f"{len(invalid_sizes)} trajectories changed a fixed test-set size"
            )
    metric_columns = [
        "mae", "rmse", "randcv_mae", "relative_mae",
        "relative_evaluation_mae", "relative_randcv_mae",
        "t0_nmae", "wx_evaluation_reference", "wx_evaluation_closure",
        "wx_randcv_reference", "wx_randcv_closure", "wx_reference", "wx_closure",
    ]
    if not np.isfinite(runs[metric_columns].to_numpy(dtype=float)).all():
        problems.append("core run metrics contain non-finite values")
    budget_zero = runs[runs["budget_count"].eq(0)]
    for metric in ("relative_evaluation_mae", "relative_randcv_mae"):
        if not np.allclose(budget_zero[metric].to_numpy(dtype=float), 1.0, atol=1e-12, rtol=0):
            problems.append(f"budget-0 {metric} is not exactly one")
    for metric in ("wx_evaluation_closure", "wx_randcv_closure", "wx_closure"):
        if not np.allclose(
            budget_zero[metric].to_numpy(dtype=float), 0.0, atol=1e-12, rtol=0
        ):
            problems.append(f"budget-0 {metric} is not exactly zero")
    if not np.allclose(
        runs["wx_reference"].to_numpy(dtype=float),
        runs["wx_evaluation_reference"].to_numpy(dtype=float),
        atol=0,
        rtol=0,
    ):
        problems.append("legacy wx_reference alias differs from OOD evaluation W_x")
    if not np.allclose(
        runs["wx_closure"].to_numpy(dtype=float),
        runs["wx_evaluation_closure"].to_numpy(dtype=float),
        atol=0,
        rtol=0,
    ):
        problems.append("legacy wx_closure alias differs from OOD evaluation closure")
    canonical_events = events[events["policy"].isin(["wax_contribution", "random"])].copy()
    invalid_event_manifests = set(events["manifest_id"].astype(str)) - expected_manifests
    if invalid_event_manifests:
        problems.append("selection events contain unknown manifest IDs")
    else:
        leaked_events = []
        duplicate_event_trajectories = []
        for trajectory_id, group in events.groupby("trajectory_id", dropna=False):
            manifest_id = str(group["manifest_id"].iloc[0])
            bundle = bundles_by_manifest[manifest_id]
            selected = group["sample_id"].astype(str)
            if not set(selected).issubset(set(bundle.manifest.pool_ids)):
                leaked_events.append(str(trajectory_id))
            if selected.duplicated().any():
                duplicate_event_trajectories.append(str(trajectory_id))
        if leaked_events:
            problems.append(
                f"{len(leaked_events)} trajectories selected IDs outside the acquisition pool"
            )
        if duplicate_event_trajectories:
            problems.append(
                f"{len(duplicate_event_trajectories)} trajectories selected a sample more than once"
            )
    keys = ["manifest_id", "policy", "acquisition_seed", "budget_count"]
    sequences = (
        canonical_events.sort_values(["selection_rank", "sample_id"])
        .groupby(keys + ["model_name"])["sample_id"].apply(tuple).reset_index()
    )
    if not sequences.groupby(keys)["sample_id"].nunique().eq(1).all():
        problems.append("WaX/random selections differ across models")
    if problems:
        raise RuntimeError("model comparison validation failed: " + "; ".join(problems))
    result = {
        "trajectory_count": int(runs["trajectory_id"].nunique()),
        "run_row_count": len(runs), "selection_event_count": len(events),
        "tuning_count": len(tuning), "failure_count": len(failures),
        "models": sorted(runs["model_name"].unique().tolist()),
        "policies": sorted(runs["policy"].unique().tolist()),
        "tasks": sorted(runs["task_id"].unique().tolist()),
    }
    atomic_json(root / "validation_summary.json", result)
    return result


def smoke_validate_models(config: ModelComparisonConfig) -> dict[str, Any]:
    """Exercise every installed model on the smallest real T0 without starting tuning."""

    bundles = discover_bundles(config)
    canonical = _canonical_rows_for_config(config, bundles)
    bundle = min(bundles, key=lambda value: (len(value.t0), value.manifest.task_id, value.manifest.loco_cluster))
    raw_train = bundle.features(bundle.t0)
    raw_evaluation = bundle.features(bundle.evaluation)
    preprocessor = _preprocessor(config).fit(raw_train)
    train_x = preprocessor.transform(raw_train).to_numpy(dtype=float)
    evaluation_x = preprocessor.transform(raw_evaluation).to_numpy(dtype=float)
    y = bundle.target_values(bundle.t0, label="T0")
    models = {}
    for model_name in config.models:
        params = parameter_grid(model_name)[0]
        committee = PredictionCommittee(
            model_name, params, config.committee.seeds, config.runtime.estimator_threads
        ).fit(train_x, y)
        mean, standard_deviation = committee.predict_mean_sd(evaluation_x)
        if not np.isfinite(mean).all() or not np.isfinite(standard_deviation).all():
            raise RuntimeError(f"{model_name} smoke predictions are non-finite")
        models[model_name] = {
            "params": params, "parameter_hash": committee.parameter_hash,
            "committee_hash": committee.committee_hash, "prediction_count": len(mean),
            "prediction_mean": float(mean.mean()), "mean_prediction_sd": float(standard_deviation.mean()),
            "near_zero_committee_sd": bool(float(standard_deviation.mean()) < 1e-12),
        }
    result = {
        "manifest_count": len(bundles), "canonical_selection_row_count": len(canonical),
        "smallest_t0_task": bundle.manifest.task_id,
        "smallest_t0_cluster": bundle.manifest.loco_cluster,
        "smallest_t0_size": len(bundle.t0), "evaluation_size": len(bundle.evaluation),
        "committee_seeds": list(config.committee.seeds), "models": models,
        "evaluation_disjoint_from_pool": not bool(
            set(bundle.manifest.evaluation_ids) & set(bundle.manifest.pool_ids)
        ),
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(config.output_dir / "smoke_validation.json", result)
    return result
