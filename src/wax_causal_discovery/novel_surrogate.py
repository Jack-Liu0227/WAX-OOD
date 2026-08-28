"""Deterministic full-vector surrogate committees for novel candidate scoring."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from wax.acquisition.models import TrainOnlyPreprocessor, create_regressor

from .novel_config import SurrogateSpec

SURROGATE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class SurrogatePrediction:
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    committee_sd: np.ndarray


@dataclass
class SurrogateBundle:
    """One task's necessary preprocessing, fitted committee, and calibration metadata."""

    schema_version: int
    task_id: str
    target_column: str
    objective: str
    feature_order: tuple[str, ...]
    selected_models: tuple[str, ...]
    selected_params: dict[str, dict[str, Any]]
    seeds: tuple[int, ...]
    preprocessor: TrainOnlyPreprocessor
    estimators: tuple[Any, ...]
    interval_quantile: float
    residual_radius: float
    oof_mae: float
    target_mean: float
    target_std: float
    fit_size: int
    metadata: dict[str, Any]

    def predict(self, frame: pd.DataFrame) -> SurrogatePrediction:
        missing = sorted(set(self.feature_order).difference(frame.columns))
        if missing:
            raise KeyError(f"candidate frame is missing model features: {missing}")
        transformed = self.preprocessor.transform(frame.loc[:, list(self.feature_order)])
        matrix = transformed.to_numpy(dtype=float)
        predictions = np.vstack(
            [np.asarray(estimator.predict(matrix), dtype=float) for estimator in self.estimators]
        )
        mean = predictions.mean(axis=0)
        committee_sd = predictions.std(axis=0, ddof=1) if len(predictions) > 1 else np.zeros(len(mean))
        expansion = self.residual_radius + committee_sd
        return SurrogatePrediction(
            mean=mean,
            low=mean - expansion,
            high=mean + expansion,
            committee_sd=committee_sd,
        )


def _selected_model_rows(
    tuning_table: pd.DataFrame,
    task_id: str,
    spec: SurrogateSpec,
) -> tuple[tuple[str, ...], dict[str, dict[str, Any]], dict[str, float]]:
    required = {"task_id", "model_name", "best_params", "best_cv_mae"}
    missing = sorted(required.difference(tuning_table.columns))
    if missing:
        raise KeyError(f"surrogate tuning table is missing columns: {missing}")
    current = tuning_table[tuning_table["task_id"].astype(str) == str(task_id)].copy()
    current = current[current["model_name"].isin(spec.model_names)]
    if current.empty:
        raise ValueError(f"no configured tuning rows are available for task {task_id}")
    scores = (
        current.groupby("model_name", as_index=False)["best_cv_mae"]
        .mean()
        .sort_values(["best_cv_mae", "model_name"], kind="mergesort")
    )
    selected = tuple(scores["model_name"].head(spec.select_top).astype(str))
    if len(selected) != spec.select_top:
        raise ValueError(
            f"task {task_id} has only {len(selected)} tuned model families; "
            f"expected {spec.select_top}"
        )
    params: dict[str, dict[str, Any]] = {}
    mean_mae: dict[str, float] = {}
    for name in selected:
        rows = current[current["model_name"] == name].copy()
        rows["_params"] = rows["best_params"].map(
            lambda value: json.dumps(json.loads(str(value)), sort_keys=True, separators=(",", ":"))
        )
        grouped = (
            rows.groupby("_params", as_index=False)
            .agg(count=("best_cv_mae", "size"), mae=("best_cv_mae", "mean"))
            .sort_values(["count", "mae", "_params"], ascending=[False, True, True])
        )
        chosen = str(grouped.iloc[0]["_params"])
        params[name] = dict(json.loads(chosen))
        if name == "sklearn_rf":
            params[name] = {
                "n_estimators": spec.n_estimators,
                "min_samples_leaf": spec.min_samples_leaf,
                "max_features": spec.max_features,
                **params[name],
            }
        mean_mae[name] = float(rows["best_cv_mae"].mean())
    return selected, params, mean_mae


def _splits(
    frame: pd.DataFrame,
    groups: pd.Series | None,
    folds: int,
) -> tuple[tuple[tuple[np.ndarray, np.ndarray], ...], dict[str, Any]]:
    if groups is not None:
        if len(groups) != len(frame):
            raise ValueError("surrogate groups must align one-to-one with feature rows")
        usable = groups.notna() & groups.astype(str).str.strip().ne("")
        if usable.all():
            values = groups.astype(str)
            unique = int(values.nunique())
            if unique >= 2:
                split_count = min(folds, unique)
                splitter = GroupKFold(n_splits=split_count)
                return tuple(splitter.split(frame, groups=values)), {
                    "strategy": "group_kfold",
                    "n_splits": split_count,
                    "group_count": unique,
                }
    splitter = KFold(n_splits=folds, shuffle=True, random_state=314159)
    return tuple(splitter.split(frame)), {
        "strategy": "kfold",
        "n_splits": folds,
        "group_count": 0 if groups is None else int(groups.dropna().astype(str).nunique()),
    }


def fit_surrogate_bundle(
    *,
    task_id: str,
    target_column: str,
    objective: str,
    features: pd.DataFrame,
    target: pd.Series | np.ndarray,
    groups: pd.Series | None,
    spec: SurrogateSpec,
    metadata: dict[str, Any] | None = None,
) -> SurrogateBundle:
    """Fit a task committee and calibrate a symmetric OOF residual interval."""

    if objective not in {"maximize", "minimize"}:
        raise ValueError("objective must be maximize or minimize")
    if features.empty or features.columns.has_duplicates:
        raise ValueError("surrogate features must be a non-empty unique-column frame")
    y = np.asarray(target, dtype=float)
    if y.ndim != 1 or len(y) != len(features) or not np.isfinite(y).all():
        raise ValueError("surrogate target must be one finite value per feature row")
    if len(features) < spec.folds * 3:
        raise ValueError("surrogate fitting has too few rows for the configured folds")
    tuning = pd.read_csv(spec.tuning_table)
    selected, params, tuning_mae = _selected_model_rows(tuning, task_id, spec)
    fold_pairs, split_metadata = _splits(features, groups, spec.folds)
    oof = np.full(len(features), np.nan, dtype=float)
    calibration_seed = int(spec.seeds[0])
    for train_index, validation_index in fold_pairs:
        train = features.iloc[train_index]
        validation = features.iloc[validation_index]
        preprocessor = TrainOnlyPreprocessor()
        train_x = preprocessor.fit_transform(train).to_numpy(dtype=float)
        validation_x = preprocessor.transform(validation).to_numpy(dtype=float)
        fold_predictions: list[np.ndarray] = []
        for name in selected:
            model = create_regressor(
                name,
                params[name],
                calibration_seed,
                thread_count=1,
                training_size=len(train),
            ).fit(train_x, y[train_index])
            fold_predictions.append(model.predict(validation_x))
        oof[validation_index] = np.mean(fold_predictions, axis=0)
    if not np.isfinite(oof).all():
        raise RuntimeError("surrogate OOF calibration did not cover every row")
    residuals = np.abs(y - oof)
    radius = float(np.quantile(residuals, spec.interval_quantile, method="higher"))
    preprocessor = TrainOnlyPreprocessor()
    full_x = preprocessor.fit_transform(features).to_numpy(dtype=float)
    estimators: list[Any] = []
    for name in selected:
        for seed in spec.seeds:
            estimators.append(
                create_regressor(
                    name,
                    params[name],
                    int(seed),
                    thread_count=1,
                    training_size=len(features),
                ).fit(full_x, y)
            )
    return SurrogateBundle(
        schema_version=SURROGATE_SCHEMA_VERSION,
        task_id=str(task_id),
        target_column=str(target_column),
        objective=str(objective),
        feature_order=tuple(map(str, features.columns)),
        selected_models=selected,
        selected_params=params,
        seeds=tuple(int(seed) for seed in spec.seeds),
        preprocessor=preprocessor,
        estimators=tuple(estimators),
        interval_quantile=float(spec.interval_quantile),
        residual_radius=radius,
        oof_mae=float(np.mean(residuals)),
        target_mean=float(np.mean(y)),
        target_std=float(np.std(y, ddof=1)),
        fit_size=len(features),
        metadata={
            **(metadata or {}),
            "tuning_mean_mae": tuning_mae,
            "validation_split": split_metadata,
        },
    )


def save_surrogate_bundle(bundle: SurrogateBundle, path: str | Path) -> Path:
    """Atomically persist one necessary task model bundle."""

    if bundle.schema_version != SURROGATE_SCHEMA_VERSION or not bundle.estimators:
        raise ValueError("invalid surrogate bundle")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(descriptor)
        temporary = Path(name)
        joblib.dump(bundle, temporary, compress=3, protocol=5)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    load_surrogate_bundle(target)
    return target


def load_surrogate_bundle(path: str | Path) -> SurrogateBundle:
    """Load and validate a trusted local surrogate bundle."""

    candidate = Path(path)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    bundle = joblib.load(candidate)
    if not isinstance(bundle, SurrogateBundle):
        raise ValueError(f"not a novel-design surrogate bundle: {candidate}")
    if bundle.schema_version != SURROGATE_SCHEMA_VERSION:
        raise ValueError(f"unsupported surrogate schema: {bundle.schema_version}")
    if not bundle.estimators or not bundle.feature_order:
        raise ValueError("surrogate bundle is incomplete")
    return bundle
