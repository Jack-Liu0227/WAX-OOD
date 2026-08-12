from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .models import (
    MODEL_NAMES,
    TrainOnlyPreprocessor,
    create_regressor,
    ids_hash,
    model_signature,
    stable_hash,
)


TUNING_SEED = 314159


MODEL_GRIDS: dict[str, dict[str, Sequence[Any]]] = {
    "sklearn_rf": {
        "n_estimators": (256,),
        "max_features": (0.5, 1.0),
        "min_samples_leaf": (1, 3, 5),
    },
    "xgboost": {
        "n_estimators": (300, 600),
        "learning_rate": (0.03, 0.07),
        "max_depth": (3, 6),
        "subsample": (0.8,),
        "colsample_bytree": (0.8,),
    },
    "lightgbm": {
        "n_estimators": (300, 600),
        "learning_rate": (0.03, 0.07),
        "num_leaves": (15, 31),
        "min_child_samples": (10,),
    },
    "catboost": {
        "iterations": (300, 600),
        "learning_rate": (0.03, 0.07),
        "depth": (4, 6),
        "l2_leaf_reg": (3.0,),
    },
    "mlp": {
        "hidden_layer_sizes": ((64,), (128,), (64, 32)),
        "activation": ("relu", "tanh"),
        "alpha": (1e-4, 1e-3),
        "max_iter": (2000,),
    },
}


def parameter_grid(model_name: str) -> tuple[dict[str, Any], ...]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown acquisition model: {model_name}")
    grid = MODEL_GRIDS[model_name]
    names = tuple(grid)
    return tuple(
        dict(zip(names, combination, strict=True))
        for combination in itertools.product(*(grid[name] for name in names))
    )


@dataclass(frozen=True, slots=True)
class TuningResult:
    task_id: str
    loco_cluster: int
    model_name: str
    t0_ids_hash: str
    feature_hash: str
    target_name: str
    grid_hash: str
    tuning_seed: int
    n_splits: int
    best_params: dict[str, Any]
    best_cv_mae: float
    candidate_count: int
    fold_scores: tuple[float, ...]
    cache_key: str

    @property
    def parameter_hash(self) -> str:
        return stable_hash({"model_name": self.model_name, "params": self.best_params})

    def record(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["best_params"] = json.dumps(
            self.best_params, sort_keys=True, separators=(",", ":")
        )
        payload["fold_scores"] = json.dumps(list(self.fold_scores), separators=(",", ":"))
        payload["parameter_hash"] = self.parameter_hash
        return payload


def _cache_key(
    task_id: str,
    loco_cluster: int,
    model_name: str,
    t0_ids: Iterable[str],
    feature_names: Sequence[str],
    target_name: str,
) -> tuple[str, dict[str, str]]:
    parts = {
        "t0_ids_hash": ids_hash(tuple(map(str, t0_ids))),
        "feature_hash": stable_hash(list(map(str, feature_names))),
        "grid_hash": stable_hash(
            MODEL_GRIDS[model_name]
            if model_name not in {"lightgbm", "catboost"}
            else {"grid": MODEL_GRIDS[model_name], "implementation": model_signature(model_name, {})}
        ),
    }
    key = stable_hash(
        {
            "task_id": task_id,
            "loco_cluster": int(loco_cluster),
            "model_name": model_name,
            "target_name": target_name,
            "tuning_seed": TUNING_SEED,
            **parts,
        }
    )
    return key, parts


def tune_model_t0(
    *,
    task_id: str,
    loco_cluster: int,
    model_name: str,
    x: pd.DataFrame,
    y: np.ndarray,
    target_name: str,
    cache_dir: str | Path,
    thread_count: int = 1,
    missing: str = "median",
    variance_floor_abs: float = 0.0,
    variance_floor_rel: float = 1e-8,
) -> TuningResult:
    """Tune once using only T0; preprocessing is fitted independently in each CV fold."""

    values = np.asarray(y, dtype=float)
    if len(x) != len(values) or len(x) < 3 or not np.isfinite(values).all():
        raise ValueError("T0 tuning requires at least three aligned finite targets")
    key, parts = _cache_key(
        task_id, loco_cluster, model_name, x.index, tuple(x.columns), target_name
    )
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{key}.json"
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("cache_key") != key:
            raise ValueError(f"tuning cache key mismatch: {cache_path}")
        payload["fold_scores"] = tuple(float(value) for value in payload["fold_scores"])
        payload["best_params"] = dict(payload["best_params"])
        return TuningResult(**payload)

    splitter = KFold(n_splits=3, shuffle=True, random_state=TUNING_SEED)
    candidates = parameter_grid(model_name)
    scored: list[tuple[float, str, dict[str, Any], tuple[float, ...]]] = []
    for params in candidates:
        fold_scores: list[float] = []
        for train_index, validation_index in splitter.split(x):
            train = x.iloc[train_index]
            validation = x.iloc[validation_index]
            preprocessor = TrainOnlyPreprocessor(
                missing=missing,
                variance_floor_abs=variance_floor_abs,
                variance_floor_rel=variance_floor_rel,
            )
            train_x = preprocessor.fit_transform(train).to_numpy(dtype=float)
            validation_x = preprocessor.transform(validation).to_numpy(dtype=float)
            model = create_regressor(
                model_name,
                params,
                TUNING_SEED,
                thread_count=thread_count,
                training_size=len(train_index),
            ).fit(train_x, values[train_index])
            prediction = model.predict(validation_x)
            fold_scores.append(float(np.mean(np.abs(prediction - values[validation_index]))))
        scored.append((float(np.mean(fold_scores)), stable_hash(params), params, tuple(fold_scores)))
    best_mae, _, best_params, best_folds = min(scored, key=lambda item: (item[0], item[1]))
    result = TuningResult(
        task_id=str(task_id),
        loco_cluster=int(loco_cluster),
        model_name=str(model_name),
        t0_ids_hash=parts["t0_ids_hash"],
        feature_hash=parts["feature_hash"],
        target_name=str(target_name),
        grid_hash=parts["grid_hash"],
        tuning_seed=TUNING_SEED,
        n_splits=3,
        best_params=dict(best_params),
        best_cv_mae=float(best_mae),
        candidate_count=len(candidates),
        fold_scores=best_folds,
        cache_key=key,
    )
    temporary = cache_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(asdict(result), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(cache_path)
    return result
