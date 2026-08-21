"""Train CatBoost on existing Random-CV folds and relate performance to ``R_x``.

The module deliberately consumes the canonical split artifacts instead of
creating new folds.  Every preprocessing fit and hyperparameter decision is
confined to the corresponding outer-training data.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import gc
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from severity_map.splits import SeveritySplit, discover_splits, load_frames
from wax.acquisition.models import TrainOnlyPreprocessor, create_regressor, stable_hash
from wax.acquisition.tuning import MODEL_GRIDS, TUNING_SEED


DEFAULT_TASKS: tuple[str, ...] = (
    "Al-UTS",
    "HEA-El",
    "HEA-UTS",
    "Matbench Steel-YS",
    "Steel-El",
    "Steel-UTS",
    "Ti-El",
    "Ti-UTS",
    "Matbench log-GVRH",
    "Matbench log-KVRH",
)
MODEL_FAMILY = "CatBoost"
MODEL_NAME = "catboost"
OUTER_SPLIT_STRATEGY = "random_cv_baseline"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 42
DEFAULT_INNER_SPLITS = 3
DEFAULT_BOOTSTRAP_REPLICATES = 2000
CORRELATION_METRICS: tuple[str, ...] = ("pooled_r2", "pooled_nrmse")
CORRELATION_SUBSETS: tuple[str, ...] = (
    "all_10",
    "main_8",
    "without_kvrh",
    "kvrh_gvrh_pair",
)


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    project_root: Path
    split_root: Path
    rx_summary_path: Path
    output_dir: Path
    tasks: tuple[str, ...] = DEFAULT_TASKS
    inner_splits: int = DEFAULT_INNER_SPLITS
    tuning_seed: int = TUNING_SEED
    model_seed: int = DEFAULT_MODEL_SEED
    thread_count: int = 1
    max_inner_candidates: int | None = None
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES
    bootstrap_seed: int = 42
    dpi: int = 600
    save_models: bool = True
    render_figures: bool = True


@dataclass(slots=True)
class AnalysisResult:
    fold_metrics: pd.DataFrame
    task_metrics: pd.DataFrame
    correlations: pd.DataFrame
    prediction_paths: list[Path] = field(default_factory=list)
    model_paths: list[Path] = field(default_factory=list)
    output_paths: list[Path] = field(default_factory=list)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _slug(value: str) -> str:
    result = "".join(character if character.isalnum() else "_" for character in value)
    return result.strip("_") or "unnamed"


def _normalise_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("sample ID contains a missing value")
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if np.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text


def _sample_ids(train: pd.DataFrame, test: pd.DataFrame, split: SeveritySplit) -> tuple[pd.Series, pd.Series, str]:
    for key in ("ID", "__row_id__", "__source_index__"):
        if key in train.columns and key in test.columns:
            train_ids = train[key].map(_normalise_id)
            test_ids = test[key].map(_normalise_id)
            return train_ids, test_ids, key
    raise KeyError(f"{split.key} has no shared sample identity column")


def _validate_frames(
    split: SeveritySplit,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    missing = [column for column in (*split.feature_columns, split.target) if column not in train or column not in test]
    if missing:
        raise KeyError(f"{split.key} is missing required columns: {missing}")
    train_ids, test_ids, identity_column = _sample_ids(train, test, split)
    if train_ids.duplicated().any() or test_ids.duplicated().any():
        raise ValueError(f"{split.key} has duplicate sample IDs in train or test")
    overlap = set(train_ids).intersection(test_ids)
    if overlap:
        raise ValueError(f"{split.key} has train/test sample overlap: {sorted(overlap)[:5]}")
    train = train.copy()
    test = test.copy()
    train["__analysis_sample_id__"] = train_ids.to_numpy()
    test["__analysis_sample_id__"] = test_ids.to_numpy()
    train[split.target] = pd.to_numeric(train[split.target], errors="coerce")
    test[split.target] = pd.to_numeric(test[split.target], errors="coerce")
    for frame, label in ((train, "train"), (test, "test")):
        values = frame.loc[:, list(split.feature_columns)].apply(pd.to_numeric, errors="coerce")
        if np.isinf(values.to_numpy(dtype=float)).any():
            raise ValueError(f"{split.key} {label} features contain infinite values")
        if not np.isfinite(frame[split.target].to_numpy(dtype=float)).all():
            raise ValueError(f"{split.key} {label} target contains non-finite values")
    return train, test, identity_column


def _parameter_grid(max_candidates: int | None) -> tuple[dict[str, Any], ...]:
    grid = MODEL_GRIDS[MODEL_NAME]
    names = tuple(grid)
    candidates: list[dict[str, Any]] = []
    import itertools

    for combination in itertools.product(*(grid[name] for name in names)):
        candidates.append(dict(zip(names, combination, strict=True)))
    if max_candidates is not None:
        if max_candidates < 1:
            raise ValueError("max_inner_candidates must be positive")
        candidates = candidates[:max_candidates]
    return tuple(candidates)


def _fit_model(
    features: pd.DataFrame,
    targets: np.ndarray,
    params: dict[str, Any],
    *,
    seed: int,
    thread_count: int,
) -> Any:
    matrix = np.asarray(features, dtype=float)
    values = np.asarray(targets, dtype=float)
    model = create_regressor(
        MODEL_NAME,
        params,
        seed,
        thread_count=thread_count,
        training_size=len(values),
    )
    model.fit(matrix, values)
    return model


def _nested_tune(
    x_outer: pd.DataFrame,
    y_outer: np.ndarray,
    *,
    inner_splits: int,
    tuning_seed: int,
    thread_count: int,
    candidates: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    if len(x_outer) < inner_splits:
        raise ValueError("outer training set is smaller than inner_splits")
    splitter = KFold(n_splits=inner_splits, shuffle=True, random_state=tuning_seed)
    rows: list[dict[str, Any]] = []
    for candidate_index, params in enumerate(candidates):
        fold_scores: list[float] = []
        for inner_fold, (train_index, validation_index) in enumerate(splitter.split(x_outer)):
            preprocessor = TrainOnlyPreprocessor()
            train_x = preprocessor.fit_transform(x_outer.iloc[train_index])
            validation_x = preprocessor.transform(x_outer.iloc[validation_index])
            model = _fit_model(
                train_x,
                y_outer[train_index],
                params,
                seed=tuning_seed,
                thread_count=thread_count,
            )
            prediction = model.predict(validation_x.to_numpy(dtype=float))
            fold_scores.append(float(mean_absolute_error(y_outer[validation_index], prediction)))
            del model, preprocessor, train_x, validation_x, prediction
            gc.collect()
        rows.append(
            {
                "candidate_index": candidate_index,
                "params": json.dumps(params, sort_keys=True, separators=(",", ":")),
                "mean_inner_mae": float(np.mean(fold_scores)),
                "inner_mae_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                "inner_fold_mae": json.dumps(fold_scores),
                "parameter_hash": stable_hash(params),
            }
        )
    tuning = pd.DataFrame.from_records(rows)
    winner = min(rows, key=lambda row: (row["mean_inner_mae"], row["parameter_hash"]))
    return json.loads(winner["params"]), tuning


def _metrics(y_true: np.ndarray, prediction: np.ndarray, task_sd: float) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, prediction)))
    return {
        "r2": float(r2_score(y_true, prediction)) if len(y_true) >= 2 else float("nan"),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, prediction)),
        "nrmse": rmse / task_sd if task_sd > 0 else float("nan"),
    }


def _load_rx(path: Path, tasks: Sequence[str]) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"R_x summary does not exist: {path}")
    frame = pd.read_csv(path)
    required = {"task_id", "method_short", "Rx"}
    if not required.issubset(frame.columns):
        raise KeyError(f"R_x summary is missing columns: {sorted(required - set(frame.columns))}")
    selected = frame[frame["method_short"].eq("Extra.")].copy()
    values: dict[str, float] = {}
    for task in tasks:
        rows = selected[selected["task_id"].eq(task)]
        if len(rows) != 1:
            raise ValueError(f"expected one Extrapolation R_x row for {task}, found {len(rows)}")
        value = float(rows["Rx"].iloc[0])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid Extrapolation R_x for {task}: {value}")
        values[task] = value
    return values


def _validate_task_splits(splits: Sequence[SeveritySplit], tasks: Sequence[str]) -> dict[str, list[SeveritySplit]]:
    grouped: dict[str, list[SeveritySplit]] = {task: [] for task in tasks}
    for split in splits:
        if split.task_id in grouped:
            grouped[split.task_id].append(split)
    for task, task_splits in grouped.items():
        if len(task_splits) != 5:
            raise ValueError(f"{task} requires exactly five Random-CV folds, found {len(task_splits)}")
        folds = sorted(split.fold for split in task_splits)
        if folds != [f"fold_{i}" for i in range(5)]:
            raise ValueError(f"{task} has unexpected fold labels: {folds}")
    return {task: sorted(value, key=lambda split: split.fold) for task, value in grouped.items()}


def _load_task_folds(
    task: str,
    task_splits: Sequence[SeveritySplit],
) -> tuple[list[tuple[SeveritySplit, pd.DataFrame, pd.DataFrame, str]], float]:
    loaded: list[tuple[SeveritySplit, pd.DataFrame, pd.DataFrame, str]] = []
    universes: list[set[str]] = []
    all_test_ids: list[str] = []
    all_test_targets: list[np.ndarray] = []
    for split in task_splits:
        train, test = load_frames(split)
        train, test, identity_column = _validate_frames(split, train, test)
        train_ids = set(train["__analysis_sample_id__"].astype(str))
        test_ids = set(test["__analysis_sample_id__"].astype(str))
        universes.append(train_ids | test_ids)
        all_test_ids.extend(sorted(test_ids))
        all_test_targets.append(test[split.target].to_numpy(dtype=float))
        loaded.append((split, train, test, identity_column))
    if any(universe != universes[0] for universe in universes[1:]):
        raise ValueError(f"{task} Random-CV folds do not share the same sample universe")
    if len(all_test_ids) != len(set(all_test_ids)):
        raise ValueError(f"{task} Random-CV test samples do not appear exactly once")
    if set(all_test_ids) != universes[0]:
        missing = sorted(universes[0] - set(all_test_ids))
        raise ValueError(f"{task} Random-CV test folds do not cover the task: {missing[:5]}")
    task_sd = float(np.std(np.concatenate(all_test_targets), ddof=0))
    if not np.isfinite(task_sd) or task_sd <= 0:
        raise ValueError(f"{task} target standard deviation must be positive")
    return loaded, task_sd


def _correlation(
    task_metrics: pd.DataFrame,
    *,
    metric: str,
    subset: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if subset == "all_10":
        frame = task_metrics.copy()
    elif subset == "main_8":
        frame = task_metrics[~task_metrics["task_id"].isin({"Matbench log-GVRH", "Matbench log-KVRH"})].copy()
    elif subset == "without_kvrh":
        frame = task_metrics[task_metrics["task_id"].ne("Matbench log-KVRH")].copy()
    elif subset == "kvrh_gvrh_pair":
        frame = task_metrics[task_metrics["task_id"].isin({"Matbench log-GVRH", "Matbench log-KVRH"})].copy()
    else:
        raise ValueError(f"unknown correlation subset: {subset}")
    x = frame[metric].to_numpy(dtype=float)
    y = frame["extrapolation_rx"].to_numpy(dtype=float)
    if len(frame) < 2:
        return {
            "subset": subset,
            "metric": metric,
            "n_tasks": int(len(frame)),
            "tasks": ";".join(frame["task_id"].astype(str)),
            "includes_kvrh": bool("Matbench log-KVRH" in set(frame["task_id"])),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
            "pearson_ci_low": float("nan"),
            "pearson_ci_high": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "spearman_ci_low": float("nan"),
            "spearman_ci_high": float("nan"),
            "bootstrap_replicates": int(bootstrap_replicates),
            "bootstrap_valid_replicates": 0,
        }
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    rng = np.random.default_rng(bootstrap_seed)
    pearson_boot: list[float] = []
    spearman_boot: list[float] = []
    for _ in range(bootstrap_replicates):
        indices = rng.integers(0, len(frame), size=len(frame))
        sample_x = x[indices]
        sample_y = y[indices]
        if np.ptp(sample_x) == 0 or np.ptp(sample_y) == 0:
            continue
        pearson_boot.append(float(pearsonr(sample_x, sample_y).statistic))
        spearman_boot.append(float(spearmanr(sample_x, sample_y).statistic))
    return {
        "subset": subset,
        "metric": metric,
        "n_tasks": int(len(frame)),
        "tasks": ";".join(frame["task_id"].astype(str)),
        "includes_kvrh": bool("Matbench log-KVRH" in set(frame["task_id"])),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "pearson_ci_low": float(np.quantile(pearson_boot, 0.025)) if pearson_boot else float("nan"),
        "pearson_ci_high": float(np.quantile(pearson_boot, 0.975)) if pearson_boot else float("nan"),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "spearman_ci_low": float(np.quantile(spearman_boot, 0.025)) if spearman_boot else float("nan"),
        "spearman_ci_high": float(np.quantile(spearman_boot, 0.975)) if spearman_boot else float("nan"),
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_valid_replicates": int(len(pearson_boot)),
    }


def build_correlation_table(
    task_metrics: pd.DataFrame,
    *,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = DEFAULT_MODEL_SEED,
) -> pd.DataFrame:
    """Compute the canonical correlation subsets for both Random-CV metrics."""

    required = {"task_id", "pooled_r2", "pooled_nrmse", "extrapolation_rx"}
    missing = required - set(task_metrics.columns)
    if missing:
        raise KeyError(f"task metrics are missing correlation columns: {sorted(missing)}")
    if task_metrics.empty or task_metrics["task_id"].duplicated().any():
        raise ValueError("task metrics must contain unique, non-empty task rows")
    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    numeric = task_metrics.loc[:, ["pooled_r2", "pooled_nrmse", "extrapolation_rx"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("task metrics contain non-finite correlation inputs")
    return pd.DataFrame.from_records(
        [
            _correlation(
                task_metrics,
                metric=metric,
                subset=subset,
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_seed=bootstrap_seed,
            )
            for metric in CORRELATION_METRICS
            for subset in CORRELATION_SUBSETS
        ]
    )


def _build_run_config(config: AnalysisConfig, rx: dict[str, float], candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "project_root": str(config.project_root.resolve()),
        "split_root": str(config.split_root.resolve()),
        "rx_summary_path": str(config.rx_summary_path.resolve()),
        "output_dir": str(config.output_dir.resolve()),
        "tasks": list(config.tasks),
        "model_family": MODEL_FAMILY,
        "model_name": MODEL_NAME,
        "outer_split_strategy": OUTER_SPLIT_STRATEGY,
        "outer_split_seed": DEFAULT_SPLIT_SEED,
        "inner_tuning": {
            "strategy": "nested_kfold",
            "n_splits": config.inner_splits,
            "seed": config.tuning_seed,
            "selection_metric": "MAE",
            "candidate_count": len(candidates),
            "candidates": list(candidates),
        },
        "model_seed": config.model_seed,
        "thread_count": config.thread_count,
        "preprocessing": {
            "class": "wax.acquisition.models.TrainOnlyPreprocessor",
            "missing": "median",
            "variance_floor_abs": 0.0,
            "variance_floor_rel": 1e-8,
            "fit_scope": "outer_train_or_inner_train_only",
        },
        "metrics": {
            "pooled_r2": "1 - SSE/SST on concatenated outer-test predictions",
            "pooled_nrmse": "pooled RMSE divided by task-wide target SD",
        },
        "extrapolation_rx": rx,
        "bootstrap": {
            "replicates": config.bootstrap_replicates,
            "seed": config.bootstrap_seed,
        },
        "save_models": config.save_models,
        "render_figures": config.render_figures,
    }


def run_analysis(config: AnalysisConfig) -> AnalysisResult:
    """Run the complete 10-task analysis and export auditable artifacts."""

    if config.inner_splits < 2:
        raise ValueError("inner_splits must be at least two")
    if config.thread_count < 1:
        raise ValueError("thread_count must be positive")
    if config.dpi < 300:
        raise ValueError("publication figures require dpi >= 300")
    if len(set(config.tasks)) != len(config.tasks) or not config.tasks:
        raise ValueError("tasks must be non-empty and unique")
    rx = _load_rx(config.rx_summary_path, config.tasks)
    splits = discover_splits(
        config.split_root,
        project_root=config.project_root,
        tasks=config.tasks,
        methods=("RandCV",),
    )
    grouped = _validate_task_splits(splits, config.tasks)
    candidates = _parameter_grid(config.max_inner_candidates)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output_dir / "run_config.json", _build_run_config(config, rx, candidates))

    fold_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    prediction_paths: list[Path] = []
    model_paths: list[Path] = []
    model_manifest_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []

    for task in config.tasks:
        task_splits = grouped[task]
        loaded_folds, task_sd = _load_task_folds(task, task_splits)
        all_predictions: list[pd.DataFrame] = []
        for split, train, test, identity_column in loaded_folds:
            feature_names = list(split.feature_columns)
            x_outer = train.loc[:, feature_names]
            y_outer = train[split.target].to_numpy(dtype=float)
            x_test = test.loc[:, feature_names]
            y_test = test[split.target].to_numpy(dtype=float)
            best_params, tuning = _nested_tune(
                x_outer,
                y_outer,
                inner_splits=config.inner_splits,
                tuning_seed=config.tuning_seed,
                thread_count=config.thread_count,
                candidates=candidates,
            )
            tuning.insert(0, "task_id", task)
            tuning.insert(1, "fold", split.fold)
            tuning_rows.extend(tuning.to_dict(orient="records"))

            preprocessor = TrainOnlyPreprocessor()
            train_x = preprocessor.fit_transform(x_outer)
            test_x = preprocessor.transform(x_test)
            model = _fit_model(
                train_x,
                y_outer,
                best_params,
                seed=config.model_seed,
                thread_count=config.thread_count,
            )
            prediction = np.asarray(model.predict(test_x.to_numpy(dtype=float)), dtype=float)
            if prediction.shape != y_test.shape or not np.isfinite(prediction).all():
                raise RuntimeError(f"{split.key} produced invalid predictions")
            fold_metric = _metrics(y_test, prediction, task_sd)
            prediction_frame = pd.DataFrame(
                {
                    "task_id": task,
                    "target": split.target,
                    "fold": split.fold,
                    "sample_id": test["__analysis_sample_id__"].astype(str),
                    "identity_column": identity_column,
                    "y_true": y_test,
                    "y_pred": prediction,
                }
            )
            all_predictions.append(prediction_frame)

            task_slug = _slug(task)
            prediction_path = output_dir / "predictions" / task_slug / f"{split.fold}_predictions.csv"
            _atomic_write_csv(prediction_frame, prediction_path)
            prediction_paths.append(prediction_path)

            model_path: Path | None = None
            preprocessor_path: Path | None = None
            if config.save_models:
                model_path = output_dir / "models" / task_slug / f"{split.fold}.cbm"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                estimator = getattr(model, "estimator", None)
                if estimator is None or not hasattr(estimator, "save_model"):
                    raise RuntimeError("CatBoost adapter does not expose save_model")
                estimator.save_model(str(model_path))
                preprocessor_path = output_dir / "models" / task_slug / f"{split.fold}_preprocessor.joblib"
                joblib.dump(preprocessor, preprocessor_path)
                model_paths.extend([model_path, preprocessor_path])
                model_manifest_rows.append(
                    {
                        "task_id": task,
                        "fold": split.fold,
                        "model_path": str(model_path.relative_to(output_dir)),
                        "preprocessor_path": str(preprocessor_path.relative_to(output_dir)),
                        "model_sha256": _sha256(model_path),
                        "preprocessor_sha256": _sha256(preprocessor_path),
                        "params": json.dumps(best_params, sort_keys=True, separators=(",", ":")),
                        "parameter_hash": stable_hash(best_params),
                        "fit_size": len(train),
                        "test_size": len(test),
                        "active_feature_count": len(preprocessor.active_names),
                        "train_identity_column": identity_column,
                    }
                )
            fold_rows.append(
                {
                    "task_id": task,
                    "target": split.target,
                    "fold": split.fold,
                    "representation_id": split.representation_id,
                    "representation_kind": split.representation_kind,
                    "train_n": len(train),
                    "test_n": len(test),
                    "pooled_r2": fold_metric["r2"],
                    "rmse": fold_metric["rmse"],
                    "mae": fold_metric["mae"],
                    "nrmse": fold_metric["nrmse"],
                    "inner_best_mae": float(tuning["mean_inner_mae"].min()),
                    "best_params": json.dumps(best_params, sort_keys=True, separators=(",", ":")),
                    "parameter_hash": stable_hash(best_params),
                    "active_feature_count": len(preprocessor.active_names),
                    "preprocessor_fit_ids_hash": preprocessor.metadata["fit_ids_hash"],
                    "model_path": "" if model_path is None else str(model_path.relative_to(output_dir)),
                    "prediction_path": str(prediction_path.relative_to(output_dir)),
                }
            )
            del model, train_x, test_x, x_outer, x_test
            gc.collect()

        pooled = pd.concat(all_predictions, ignore_index=True)
        if pooled["sample_id"].duplicated().any():
            raise ValueError(f"{task} Random-CV test samples are not unique across folds")
        pooled_metric = _metrics(
            pooled["y_true"].to_numpy(dtype=float),
            pooled["y_pred"].to_numpy(dtype=float),
            task_sd,
        )
        task_fold_metrics = pd.DataFrame([row for row in fold_rows if row["task_id"] == task])
        task_rows.append(
            {
                "task_id": task,
                "target": task_splits[0].target,
                "representation_id": task_splits[0].representation_id,
                "representation_kind": task_splits[0].representation_kind,
                "fold_count": len(task_splits),
                "sample_count": len(pooled),
                "pooled_r2": pooled_metric["r2"],
                "pooled_rmse": pooled_metric["rmse"],
                "pooled_mae": pooled_metric["mae"],
                "pooled_nrmse": pooled_metric["nrmse"],
                "fold_r2_mean": float(task_fold_metrics["pooled_r2"].mean()),
                "fold_r2_sd": float(task_fold_metrics["pooled_r2"].std(ddof=1)),
                "fold_nrmse_mean": float(task_fold_metrics["nrmse"].mean()),
                "fold_nrmse_sd": float(task_fold_metrics["nrmse"].std(ddof=1)),
                "target_sd": task_sd,
                "extrapolation_rx": rx[task],
                "source_rx_file": str(config.rx_summary_path.resolve()),
                "model_family": MODEL_FAMILY,
                "tuning_protocol": "nested_3fold_train_only_mae",
            }
        )

    fold_metrics = pd.DataFrame.from_records(fold_rows)
    task_metrics = pd.DataFrame.from_records(task_rows)
    correlations = build_correlation_table(
        task_metrics,
        bootstrap_replicates=config.bootstrap_replicates,
        bootstrap_seed=config.bootstrap_seed,
    )
    _atomic_write_csv(fold_metrics, output_dir / "fold_metrics.csv")
    _atomic_write_csv(task_metrics, output_dir / "task_metrics.csv")
    _atomic_write_csv(correlations, output_dir / "correlations.csv")
    _atomic_write_csv(pd.DataFrame.from_records(tuning_rows), output_dir / "inner_tuning.csv")
    if model_manifest_rows:
        _atomic_write_csv(pd.DataFrame.from_records(model_manifest_rows), output_dir / "models" / "model_manifest.csv")
    else:
        _atomic_write_csv(pd.DataFrame(), output_dir / "models" / "model_manifest.csv")

    figure_paths: list[Path] = []
    if config.render_figures:
        from .plotting import render_analysis_figures

        figure_paths = render_analysis_figures(
            task_metrics,
            correlations,
            output_dir / "figures",
            config.dpi,
        )
    output_paths = [
        output_dir / "run_config.json",
        output_dir / "fold_metrics.csv",
        output_dir / "task_metrics.csv",
        output_dir / "correlations.csv",
        output_dir / "inner_tuning.csv",
        output_dir / "models" / "model_manifest.csv",
        *prediction_paths,
        *model_paths,
        *figure_paths,
    ]
    manifest_files = []
    forbidden = {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    unexpected = [path for path in output_dir.rglob("*") if path.is_file() and path.suffix.lower() in forbidden]
    if unexpected:
        raise ValueError(f"forbidden figure formats detected: {unexpected}")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest_files.append(
                {
                    "path": path.relative_to(output_dir).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    _atomic_write_json(
        output_dir / "manifest.json",
        {
            "schema_version": 1,
            "model_family": MODEL_FAMILY,
            "task_count": len(task_metrics),
            "fold_count": len(fold_metrics),
            "saved_outer_model_count": len(model_paths) // 2 if config.save_models else 0,
            "files": manifest_files,
        },
    )
    output_paths.append(output_dir / "manifest.json")
    return AnalysisResult(
        fold_metrics=fold_metrics,
        task_metrics=task_metrics,
        correlations=correlations,
        prediction_paths=prediction_paths,
        model_paths=model_paths,
        output_paths=output_paths,
    )
