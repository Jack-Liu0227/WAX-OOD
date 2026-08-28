"""Generic leakage-safe model evaluation and paired representation statistics."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from wax.acquisition.models import TrainOnlyPreprocessor

from .artifacts import sha256_file


class Regressor(Protocol):
    """Minimum estimator protocol used by the representation evaluator."""

    def fit(self, features: np.ndarray, target: np.ndarray) -> Any: ...

    def predict(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class EvaluationFold:
    """One immutable outer train/test environment."""

    task_id: str
    protocol: str
    fold: str
    representation_id: str
    target_column: str
    id_column: str
    feature_columns: tuple[str, ...]
    train: pd.DataFrame
    test: pd.DataFrame
    representation_kind: str = ""

    def __post_init__(self) -> None:
        if not self.feature_columns or len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be non-empty and unique")
        forbidden = {self.id_column, self.target_column}.intersection(self.feature_columns)
        if forbidden:
            raise ValueError(f"feature_columns contain identity or target columns: {forbidden}")
        identity = (
            self.task_id,
            self.protocol,
            self.fold,
            self.representation_id,
            self.target_column,
            self.id_column,
        )
        if any(not value.strip() for value in identity):
            raise ValueError("fold identity values must not be blank")


@dataclass(frozen=True, slots=True)
class NestedEvaluationSettings:
    """Nested tuning and artifact settings shared by all representation arms."""

    candidates: tuple[Mapping[str, Any], ...]
    inner_splits: int = 3
    tuning_seed: int = 314159
    model_seed: int = 42
    thread_count: int = 1
    output_dir: Path | None = None
    save_models: bool = True

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("at least one model candidate is required")
        if self.inner_splits < 2:
            raise ValueError("inner_splits must be at least two")
        if self.thread_count < 1:
            raise ValueError("thread_count must be positive")


@dataclass(slots=True)
class ModelEvaluationResult:
    """Predictions, metrics, tuning, saved models, and transformed test matrices."""

    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    task_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    inner_tuning: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_manifest: pd.DataFrame = field(default_factory=pd.DataFrame)
    transformed_tests: Mapping[tuple[str, str, str, str], pd.DataFrame] = field(
        default_factory=dict
    )

    @property
    def feature_audit(self) -> Mapping[tuple[str, str, str, str], Mapping[str, pd.DataFrame]]:
        """Compatibility view containing transformed test matrices only."""

        return {key: {"model_input_test": value} for key, value in self.transformed_tests.items()}


def _validated_frame(
    fold: EvaluationFold,
    frame: pd.DataFrame,
    role: str,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    required = {fold.id_column, fold.target_column, *fold.feature_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{fold.task_id}/{fold.fold} {role} is missing columns: {missing}")
    raw_ids = frame[fold.id_column]
    ids = raw_ids.astype(str).str.strip().to_numpy()
    if raw_ids.isna().any() or pd.Index(ids).has_duplicates or any(not value for value in ids):
        raise ValueError(f"{fold.task_id}/{fold.fold} {role} IDs must be unique and non-missing")
    features = frame.loc[:, list(fold.feature_columns)].apply(pd.to_numeric, errors="coerce")
    target = pd.to_numeric(frame[fold.target_column], errors="coerce").to_numpy(dtype=float)
    matrix = features.to_numpy(dtype=float)
    if np.isinf(matrix).any() or not np.isfinite(target).all():
        raise ValueError(f"{fold.task_id}/{fold.fold} {role} has non-finite inputs")
    return ids, features, target


def _fold_target_scales(folds: Sequence[EvaluationFold]) -> dict[tuple[str, str], float]:
    """Derive task-wide target SD from exact RandomCV out-of-fold coverage."""

    records: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for fold in folds:
        if fold.protocol != "RandomCV":
            continue
        ids, _, target = _validated_frame(fold, fold.test, "test")
        records.setdefault((fold.task_id, fold.representation_id), []).append((ids, target))
    scales: dict[tuple[str, str], float] = {}
    for key, groups in records.items():
        ids = np.concatenate([group[0] for group in groups])
        target = np.concatenate([group[1] for group in groups])
        if pd.Index(ids).has_duplicates:
            raise ValueError(f"{key} RandomCV test IDs do not appear exactly once")
        scale = float(np.std(target, ddof=0))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{key} task-wide target SD must be positive")
        scales[key] = scale
    expected = {(fold.task_id, fold.representation_id) for fold in folds}
    if set(scales) != expected:
        raise ValueError("every task/representation requires RandomCV folds for target scaling")
    task_scales: dict[str, list[float]] = {}
    for (task, _representation), value in scales.items():
        task_scales.setdefault(task, []).append(value)
    for task, values in task_scales.items():
        if not np.allclose(values, values[0], rtol=0, atol=1e-12):
            raise ValueError(f"paired representations have different task-wide target SD for {task}")
    return scales


def _metric_values(y_true: np.ndarray, prediction: np.ndarray, target_sd: float) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, prediction)))
    return {
        "r2": float(r2_score(y_true, prediction)) if len(y_true) > 1 else np.nan,
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, prediction)),
        "nrmse": rmse / target_sd,
    }


def _parameter_hash(params: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(dict(params), sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _nested_tune(
    features: pd.DataFrame,
    target: np.ndarray,
    settings: NestedEvaluationSettings,
    estimator_builder: Callable[[Mapping[str, Any], int, int], Regressor],
) -> tuple[dict[str, Any], pd.DataFrame]:
    if len(features) < settings.inner_splits:
        raise ValueError("outer training set is smaller than inner_splits")
    splitter = KFold(
        n_splits=settings.inner_splits,
        shuffle=True,
        random_state=settings.tuning_seed,
    )
    rows: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(settings.candidates):
        params = dict(candidate)
        fold_scores: list[float] = []
        for train_index, validation_index in splitter.split(features):
            preprocessor = TrainOnlyPreprocessor()
            train_x = preprocessor.fit_transform(features.iloc[train_index])
            validation_x = preprocessor.transform(features.iloc[validation_index])
            model = estimator_builder(params, settings.tuning_seed, settings.thread_count)
            model.fit(train_x.to_numpy(dtype=float), target[train_index])
            prediction = np.asarray(
                model.predict(validation_x.to_numpy(dtype=float)), dtype=float
            ).reshape(-1)
            fold_scores.append(
                float(mean_absolute_error(target[validation_index], prediction))
            )
            del preprocessor, train_x, validation_x, model, prediction
            gc.collect()
        rows.append(
            {
                "candidate_index": candidate_index,
                "params": json.dumps(params, sort_keys=True, separators=(",", ":")),
                "parameter_hash": _parameter_hash(params),
                "mean_inner_mae": float(np.mean(fold_scores)),
                "inner_mae_sd": (
                    float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
                ),
                "inner_fold_mae": json.dumps(fold_scores),
            }
        )
    tuning = pd.DataFrame.from_records(rows)
    winner = min(rows, key=lambda row: (row["mean_inner_mae"], row["parameter_hash"]))
    return json.loads(str(winner["params"])), tuning


def _slug(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_")


def _atomic_joblib(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        joblib.dump(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        saver = getattr(model, "save_model", None)
        if saver is None:
            estimator = getattr(model, "estimator", None)
            saver = getattr(estimator, "save_model", None)
        if saver is None:
            raise TypeError("configured production estimator does not expose save_model")
        saver(str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _evaluation_seed_map(folds: Sequence[EvaluationFold], seed: int) -> dict[tuple[str, str, str], int]:
    environments = sorted({(fold.task_id, fold.protocol, fold.fold) for fold in folds})
    return {environment: seed + index for index, environment in enumerate(environments)}


def evaluate_nested_model_folds(
    folds: Sequence[EvaluationFold],
    estimator_builder: Callable[[Mapping[str, Any], int, int], Regressor],
    settings: NestedEvaluationSettings,
) -> ModelEvaluationResult:
    """Tune within each outer training fold and export leakage-safe artifacts."""

    if not folds:
        raise ValueError("at least one evaluation fold is required")
    scales = _fold_target_scales(folds)
    seeds = _evaluation_seed_map(folds, settings.model_seed)
    predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    transformed_tests: dict[tuple[str, str, str, str], pd.DataFrame] = {}
    seen: set[tuple[str, str, str, str]] = set()

    for fold in folds:
        key = (fold.task_id, fold.protocol, fold.fold, fold.representation_id)
        if key in seen:
            raise ValueError(f"duplicate evaluation fold: {key}")
        seen.add(key)
        train_ids, train_features, train_target = _validated_frame(fold, fold.train, "train")
        test_ids, test_features, test_target = _validated_frame(fold, fold.test, "test")
        if set(train_ids).intersection(test_ids):
            raise ValueError(f"{key} train/test IDs overlap")
        best_params, tuning = _nested_tune(
            train_features,
            train_target,
            settings,
            estimator_builder,
        )
        tuning.insert(0, "task_id", fold.task_id)
        tuning.insert(1, "protocol", fold.protocol)
        tuning.insert(2, "fold", fold.fold)
        tuning.insert(3, "representation_id", fold.representation_id)
        tuning_rows.extend(tuning.to_dict(orient="records"))

        preprocessor = TrainOnlyPreprocessor()
        train_x = preprocessor.fit_transform(train_features)
        test_x = preprocessor.transform(test_features)
        model_seed = seeds[(fold.task_id, fold.protocol, fold.fold)]
        model = estimator_builder(best_params, model_seed, settings.thread_count)
        model.fit(train_x.to_numpy(dtype=float), train_target)
        predicted = np.asarray(model.predict(test_x.to_numpy(dtype=float)), dtype=float).reshape(-1)
        if predicted.shape != test_target.shape or not np.isfinite(predicted).all():
            raise ValueError(f"{key} produced invalid predictions")
        target_sd = scales[(fold.task_id, fold.representation_id)]
        metrics = _metric_values(test_target, predicted, target_sd)
        prediction_frame = pd.DataFrame(
            {
                "task_id": fold.task_id,
                "protocol": fold.protocol,
                "fold": fold.fold,
                "representation_id": fold.representation_id,
                "sample_id": test_ids,
                "y_true": test_target,
                "y_pred": predicted,
                "absolute_error": np.abs(predicted - test_target),
                "squared_error": (predicted - test_target) ** 2,
                "target_sd": target_sd,
            }
        )
        predictions.append(prediction_frame)
        transformed = test_x.copy()
        transformed.insert(0, "sample_id", test_ids)
        transformed_tests[key] = transformed

        model_path = ""
        preprocessor_path = ""
        if settings.output_dir is not None and settings.save_models:
            model_dir = (
                settings.output_dir
                / "models"
                / _slug(fold.task_id)
                / _slug(fold.representation_id)
                / _slug(fold.protocol)
            )
            model_file = model_dir / f"{_slug(fold.fold)}.cbm"
            preprocessor_file = model_dir / f"{_slug(fold.fold)}_preprocessor.joblib"
            _atomic_model(model, model_file)
            _atomic_joblib(preprocessor, preprocessor_file)
            model_path = model_file.relative_to(settings.output_dir).as_posix()
            preprocessor_path = preprocessor_file.relative_to(settings.output_dir).as_posix()
            model_rows.append(
                {
                    "task_id": fold.task_id,
                    "protocol": fold.protocol,
                    "fold": fold.fold,
                    "representation_id": fold.representation_id,
                    "model_path": model_path,
                    "preprocessor_path": preprocessor_path,
                    "model_sha256": sha256_file(model_file),
                    "preprocessor_sha256": sha256_file(preprocessor_file),
                    "params": json.dumps(best_params, sort_keys=True, separators=(",", ":")),
                    "parameter_hash": _parameter_hash(best_params),
                    "model_seed": model_seed,
                    "fit_size": len(train_ids),
                    "test_size": len(test_ids),
                    "raw_feature_count": len(fold.feature_columns),
                    "active_feature_count": len(preprocessor.active_names),
                    "raw_feature_order": "\x1f".join(fold.feature_columns),
                    "active_feature_order": "\x1f".join(preprocessor.active_names),
                    "preprocessor_metadata": json.dumps(preprocessor.metadata, sort_keys=True),
                }
            )
        fold_rows.append(
            {
                "task_id": fold.task_id,
                "protocol": fold.protocol,
                "fold": fold.fold,
                "representation_id": fold.representation_id,
                "representation_kind": fold.representation_kind or fold.representation_id,
                "train_n": len(train_ids),
                "test_n": len(test_ids),
                "raw_feature_count": len(fold.feature_columns),
                "active_feature_count": len(preprocessor.active_names),
                "target_sd": target_sd,
                **metrics,
                "inner_best_mae": float(tuning["mean_inner_mae"].min()),
                "best_params": json.dumps(best_params, sort_keys=True, separators=(",", ":")),
                "parameter_hash": _parameter_hash(best_params),
                "model_seed": model_seed,
                "model_path": model_path,
                "preprocessor_path": preprocessor_path,
            }
        )
        del model, preprocessor, train_x, test_x
        gc.collect()

    prediction_table = pd.concat(predictions, ignore_index=True)
    fold_table = pd.DataFrame.from_records(fold_rows)
    task_rows: list[dict[str, Any]] = []
    for keys, group in prediction_table.groupby(
        ["task_id", "protocol", "representation_id"], sort=False
    ):
        if keys[1] == "RandomCV" and group["sample_id"].duplicated().any():
            raise ValueError(f"{keys} RandomCV OOF predictions contain duplicate sample IDs")
        target_sd = float(group["target_sd"].iloc[0])
        metrics = _metric_values(
            group["y_true"].to_numpy(dtype=float),
            group["y_pred"].to_numpy(dtype=float),
            target_sd,
        )
        task_rows.append(
            {
                "task_id": keys[0],
                "protocol": keys[1],
                "representation_id": keys[2],
                "fold_count": int(group["fold"].nunique()),
                "sample_count": len(group),
                "target_sd": target_sd,
                **{f"pooled_{name}": value for name, value in metrics.items()},
            }
        )
    task_metrics = pd.DataFrame.from_records(task_rows)
    random_reference = task_metrics[task_metrics["protocol"].eq("RandomCV")][
        ["task_id", "representation_id", "pooled_rmse", "pooled_mae", "pooled_nrmse"]
    ].rename(
        columns={
            "pooled_rmse": "randomcv_rmse",
            "pooled_mae": "randomcv_mae",
            "pooled_nrmse": "randomcv_nrmse",
        }
    )
    task_metrics = task_metrics.merge(
        random_reference,
        on=["task_id", "representation_id"],
        how="left",
        validate="many_to_one",
    )
    task_metrics["rmse_ratio_to_randomcv"] = (
        task_metrics["pooled_rmse"] / task_metrics["randomcv_rmse"]
    )
    task_metrics["mae_ratio_to_randomcv"] = (
        task_metrics["pooled_mae"] / task_metrics["randomcv_mae"]
    )
    return ModelEvaluationResult(
        predictions=prediction_table,
        fold_metrics=fold_table,
        task_metrics=task_metrics,
        inner_tuning=pd.DataFrame.from_records(tuning_rows),
        model_manifest=pd.DataFrame.from_records(model_rows),
        transformed_tests=transformed_tests,
    )


def evaluate_model_folds(
    folds: Sequence[EvaluationFold],
    estimator_factory: Callable[[int], Regressor],
    *,
    seed: int,
) -> ModelEvaluationResult:
    """Cheap no-grid evaluator retained for synthetic/unit usage."""

    settings = NestedEvaluationSettings(
        candidates=({},),
        inner_splits=2,
        tuning_seed=seed,
        model_seed=seed,
        save_models=False,
    )
    return evaluate_nested_model_folds(
        folds,
        lambda _params, model_seed, _threads: estimator_factory(model_seed),
        settings,
    )


def validate_paired_predictions(
    predictions: pd.DataFrame,
    representation_pair: tuple[str, str],
) -> pd.DataFrame:
    """Align two representations after exact task/fold/sample/y_true validation."""

    required = {
        "task_id",
        "protocol",
        "fold",
        "representation_id",
        "sample_id",
        "y_true",
        "y_pred",
        "target_sd",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"predictions are missing columns: {missing}")
    left_name, right_name = representation_pair
    if left_name == right_name or any(not name.strip() for name in representation_pair):
        raise ValueError("representation_pair must contain two distinct non-blank names")
    selected = predictions[predictions["representation_id"].isin(representation_pair)].copy()
    keys = ["task_id", "protocol", "fold", "sample_id"]
    if selected.duplicated([*keys, "representation_id"]).any():
        raise ValueError("predictions contain duplicate sample/representation rows")
    left = selected[selected["representation_id"].eq(left_name)].copy()
    right = selected[selected["representation_id"].eq(right_name)].copy()
    paired = left.merge(
        right,
        on=keys,
        how="outer",
        suffixes=("_left", "_right"),
        indicator=True,
        validate="one_to_one",
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("paired representations have different task/fold/sample IDs")
    left_true = pd.to_numeric(paired["y_true_left"], errors="coerce").to_numpy(dtype=float)
    right_true = pd.to_numeric(paired["y_true_right"], errors="coerce").to_numpy(dtype=float)
    if not np.array_equal(left_true, right_true):
        raise ValueError("paired representations have different y_true values")
    left_sd = pd.to_numeric(paired["target_sd_left"], errors="coerce").to_numpy(dtype=float)
    right_sd = pd.to_numeric(paired["target_sd_right"], errors="coerce").to_numpy(dtype=float)
    if not np.array_equal(left_sd, right_sd):
        raise ValueError("paired representations have different task-wide target SD")
    output = paired.loc[:, keys].copy()
    output["left_representation_id"] = left_name
    output["right_representation_id"] = right_name
    output["y_true"] = left_true
    output["target_sd"] = left_sd
    output[f"y_pred_{left_name}"] = pd.to_numeric(paired["y_pred_left"], errors="raise")
    output[f"y_pred_{right_name}"] = pd.to_numeric(paired["y_pred_right"], errors="raise")
    numeric = output[
        ["y_true", "target_sd", f"y_pred_{left_name}", f"y_pred_{right_name}"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (output["target_sd"] <= 0).any():
        raise ValueError("paired predictions contain invalid numeric values")
    for representation in representation_pair:
        error = output[f"y_pred_{representation}"] - output["y_true"]
        output[f"absolute_error_{representation}"] = np.abs(error)
        output[f"squared_error_{representation}"] = error**2
    return output.sort_values(keys, kind="stable").reset_index(drop=True)


def _paired_metrics(
    truth: np.ndarray,
    left_prediction: np.ndarray,
    right_prediction: np.ndarray,
    target_sd: float,
) -> dict[str, tuple[float, float]]:
    left = _metric_values(truth, left_prediction, target_sd)
    right = _metric_values(truth, right_prediction, target_sd)
    return {metric: (left[metric], right[metric]) for metric in ("mae", "rmse", "nrmse", "r2")}


def paired_prediction_statistics(
    paired: pd.DataFrame,
    *,
    replicates: int = 2_000,
    seed: int = 314159,
) -> pd.DataFrame:
    """Bootstrap paired ΔMAE/ΔRMSE/ΔNRMSE/ΔR² with swap-null p-values."""

    required = {
        "task_id",
        "protocol",
        "y_true",
        "target_sd",
        "left_representation_id",
        "right_representation_id",
    }
    missing = sorted(required.difference(paired.columns))
    if missing or replicates <= 0:
        raise ValueError(f"paired table is missing columns {missing} or replicates is not positive")
    rows: list[dict[str, Any]] = []
    for group_index, (keys, group) in enumerate(
        paired.groupby(["task_id", "protocol"], sort=False)
    ):
        left_name = str(group["left_representation_id"].iloc[0])
        right_name = str(group["right_representation_id"].iloc[0])
        truth = group["y_true"].to_numpy(dtype=float)
        left_prediction = group[f"y_pred_{left_name}"].to_numpy(dtype=float)
        right_prediction = group[f"y_pred_{right_name}"].to_numpy(dtype=float)
        target_sd = float(group["target_sd"].iloc[0])
        observed = _paired_metrics(truth, left_prediction, right_prediction, target_sd)
        rng = np.random.default_rng(seed + group_index)
        bootstrap: dict[str, list[float]] = {metric: [] for metric in observed}
        null: dict[str, list[float]] = {metric: [] for metric in observed}
        for _ in range(replicates):
            indices = rng.integers(0, len(group), size=len(group))
            sample = _paired_metrics(
                truth[indices],
                left_prediction[indices],
                right_prediction[indices],
                target_sd,
            )
            swap = rng.random(len(group)) < 0.5
            null_left = np.where(swap, right_prediction, left_prediction)
            null_right = np.where(swap, left_prediction, right_prediction)
            null_metrics = _paired_metrics(truth, null_left, null_right, target_sd)
            for metric in observed:
                value = sample[metric][0] - sample[metric][1]
                null_value = null_metrics[metric][0] - null_metrics[metric][1]
                if np.isfinite(value):
                    bootstrap[metric].append(float(value))
                if np.isfinite(null_value):
                    null[metric].append(float(null_value))
        for metric, (left_value, right_value) in observed.items():
            estimate = left_value - right_value
            boot = np.asarray(bootstrap[metric], dtype=float)
            null_values = np.asarray(null[metric], dtype=float)
            rows.append(
                {
                    "task_id": keys[0],
                    "protocol": keys[1],
                    "metric": metric,
                    "left_representation_id": left_name,
                    "right_representation_id": right_name,
                    "sample_count": len(group),
                    "left_value": left_value,
                    "right_value": right_value,
                    "difference_left_minus_right": estimate,
                    "ci_low": float(np.quantile(boot, 0.025)),
                    "ci_high": float(np.quantile(boot, 0.975)),
                    "swap_p_value_two_sided": float(
                        (1 + np.sum(np.abs(null_values) >= abs(estimate)))
                        / (len(null_values) + 1)
                    ),
                    "bootstrap_valid_replicates": len(boot),
                    "replicates": replicates,
                    "seed": seed + group_index,
                }
            )
    return pd.DataFrame.from_records(rows)


def build_performance_correlation_table(
    task_metrics: pd.DataFrame,
    severity_summary: pd.DataFrame,
    *,
    subsets: Mapping[str, Sequence[str]],
    replicates: int = 2_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Relate RandomCV pooled performance to same-representation Extra. Rx."""

    random_metrics = task_metrics[task_metrics["protocol"].eq("RandomCV")].copy()
    extra = severity_summary[severity_summary["method_short"].eq("Extra.")][
        ["task_id", "representation_id", "Rx"]
    ].rename(columns={"Rx": "extrapolation_rx"})
    merged = random_metrics.merge(
        extra,
        on=["task_id", "representation_id"],
        validate="one_to_one",
    )
    if merged["task_id"].duplicated().any():
        raise ValueError("profile task metrics must contain exactly one representation per task")
    rows: list[dict[str, Any]] = []
    for subset_index, (subset_name, tasks) in enumerate(subsets.items()):
        frame = merged[merged["task_id"].isin(tasks)].copy()
        if set(frame["task_id"]) != set(tasks):
            raise ValueError(f"correlation subset {subset_name} is missing configured tasks")
        for metric in ("pooled_r2", "pooled_nrmse"):
            x = frame[metric].to_numpy(dtype=float)
            y = frame["extrapolation_rx"].to_numpy(dtype=float)
            variable = len(frame) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0
            pearson = pearsonr(x, y) if variable else None
            spearman = spearmanr(x, y) if variable else None
            rng = np.random.default_rng(seed + subset_index)
            pearson_boot: list[float] = []
            spearman_boot: list[float] = []
            if variable:
                for _ in range(replicates):
                    indices = rng.integers(0, len(frame), len(frame))
                    if np.ptp(x[indices]) == 0 or np.ptp(y[indices]) == 0:
                        continue
                    pearson_boot.append(float(pearsonr(x[indices], y[indices]).statistic))
                    spearman_boot.append(float(spearmanr(x[indices], y[indices]).statistic))
            rows.append(
                {
                    "subset": subset_name,
                    "metric": metric,
                    "n_tasks": len(frame),
                    "tasks": ";".join(frame["task_id"].astype(str)),
                    "pearson_r": float(pearson.statistic) if pearson is not None else np.nan,
                    "pearson_p": float(pearson.pvalue) if pearson is not None else np.nan,
                    "pearson_ci_low": (
                        float(np.quantile(pearson_boot, 0.025)) if pearson_boot else np.nan
                    ),
                    "pearson_ci_high": (
                        float(np.quantile(pearson_boot, 0.975)) if pearson_boot else np.nan
                    ),
                    "spearman_rho": (
                        float(spearman.statistic) if spearman is not None else np.nan
                    ),
                    "spearman_p": float(spearman.pvalue) if spearman is not None else np.nan,
                    "spearman_ci_low": (
                        float(np.quantile(spearman_boot, 0.025)) if spearman_boot else np.nan
                    ),
                    "spearman_ci_high": (
                        float(np.quantile(spearman_boot, 0.975)) if spearman_boot else np.nan
                    ),
                    "bootstrap_valid_replicates": len(pearson_boot),
                    "bootstrap_replicates": replicates,
                }
            )
    return pd.DataFrame.from_records(rows)
