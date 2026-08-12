from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


MODEL_NAMES = ("sklearn_rf", "xgboost", "lightgbm", "catboost", "mlp")
MODEL_IMPLEMENTATION_IDS = {
    "sklearn_rf": "sklearn-rf-squared-error-v1",
    "xgboost": "xgboost-squared-error-v1",
    "lightgbm": "lightgbm-l2-v2",
    "catboost": "catboost-rmse-v2",
    "mlp": "sklearn-mlp-squared-error-target-scaled-v1",
}


def stable_hash(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def ids_hash(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()


def model_signature(model_name: str, params: Mapping[str, Any]) -> dict[str, Any]:
    if model_name not in MODEL_IMPLEMENTATION_IDS:
        raise ValueError(f"unknown acquisition model: {model_name}")
    payload = {"model_name": model_name, "params": dict(params)}
    # Only the two objectives corrected after the initial checkpoint schema need
    # an implementation discriminator; unchanged models retain resume-compatible hashes.
    if model_name in {"lightgbm", "catboost"}:
        payload["implementation_id"] = MODEL_IMPLEMENTATION_IDS[model_name]
    return payload


@runtime_checkable
class RegressorAdapter(Protocol):
    model_name: str
    seed: int

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RegressorAdapter": ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...

    def parameter_payload(self) -> dict[str, Any]: ...


class _EstimatorAdapter:
    def __init__(
        self,
        model_name: str,
        seed: int,
        params: Mapping[str, Any],
        estimator: Any,
    ) -> None:
        self.model_name = str(model_name)
        self.seed = int(seed)
        self.params = dict(params)
        self.estimator = estimator

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_EstimatorAdapter":
        values = _validate_training(x, y)
        self.estimator.fit(np.asarray(x, dtype=float), values)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        prediction = np.asarray(self.estimator.predict(np.asarray(x, dtype=float)), dtype=float)
        if prediction.ndim != 1 or not np.isfinite(prediction).all():
            raise RuntimeError(f"{self.model_name} produced invalid predictions")
        return prediction

    def parameter_payload(self) -> dict[str, Any]:
        return {**model_signature(self.model_name, self.params), "seed": self.seed}


class _MLPAdapter(_EstimatorAdapter):
    def __init__(self, seed: int, params: Mapping[str, Any], estimator: MLPRegressor) -> None:
        super().__init__("mlp", seed, params, estimator)
        self.target_scaler = StandardScaler()

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_MLPAdapter":
        values = _validate_training(x, y)
        scaled = self.target_scaler.fit_transform(values.reshape(-1, 1)).ravel()
        self.estimator.fit(np.asarray(x, dtype=float), scaled)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scaled = np.asarray(self.estimator.predict(np.asarray(x, dtype=float)), dtype=float)
        prediction = self.target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()
        if not np.isfinite(prediction).all():
            raise RuntimeError("mlp produced invalid predictions")
        return prediction


def _validate_training(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    matrix = np.asarray(x, dtype=float)
    values = np.asarray(y, dtype=float)
    if matrix.ndim != 2 or values.ndim != 1 or len(matrix) != len(values):
        raise ValueError("training features and targets must align one-to-one")
    if len(values) < 2 or not np.isfinite(matrix).all() or not np.isfinite(values).all():
        raise ValueError("training data must contain at least two finite rows")
    return values


def create_regressor(
    model_name: str,
    params: Mapping[str, Any],
    seed: int,
    *,
    thread_count: int = 1,
    training_size: int | None = None,
) -> RegressorAdapter:
    """Create one deterministic numerical regressor with a common adapter API."""

    name = str(model_name)
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown acquisition model: {name}")
    if thread_count <= 0:
        raise ValueError("thread_count must be positive")
    values = dict(params)
    if name == "sklearn_rf":
        estimator = RandomForestRegressor(
            n_estimators=int(values.get("n_estimators", 256)),
            max_features=values.get("max_features", 1.0),
            min_samples_leaf=int(values.get("min_samples_leaf", 1)),
            max_depth=values.get("max_depth"),
            random_state=int(seed),
            n_jobs=int(thread_count),
        )
        return _EstimatorAdapter(name, seed, values, estimator)
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover - exercised by dependency smoke
            raise RuntimeError("xgboost is required for the xgboost acquisition model") from exc
        estimator = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=int(values.get("n_estimators", 300)),
            learning_rate=float(values.get("learning_rate", 0.03)),
            max_depth=int(values.get("max_depth", 3)),
            subsample=float(values.get("subsample", 0.8)),
            colsample_bytree=float(values.get("colsample_bytree", 0.8)),
            random_state=int(seed),
            n_jobs=int(thread_count),
            tree_method="hist",
            verbosity=0,
        )
        return _EstimatorAdapter(name, seed, values, estimator)
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("lightgbm is required for the lightgbm acquisition model") from exc
        estimator = LGBMRegressor(
            objective="regression",
            n_estimators=int(values.get("n_estimators", 300)),
            learning_rate=float(values.get("learning_rate", 0.03)),
            num_leaves=int(values.get("num_leaves", 15)),
            min_child_samples=int(values.get("min_child_samples", 10)),
            random_state=int(seed),
            n_jobs=int(thread_count),
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        return _EstimatorAdapter(name, seed, values, estimator)
    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("catboost is required for the catboost acquisition model") from exc
        estimator = CatBoostRegressor(
            loss_function="RMSE",
            iterations=int(values.get("iterations", 300)),
            learning_rate=float(values.get("learning_rate", 0.03)),
            depth=int(values.get("depth", 4)),
            l2_leaf_reg=float(values.get("l2_leaf_reg", 3.0)),
            random_seed=int(seed),
            thread_count=int(thread_count),
            verbose=False,
            allow_writing_files=False,
        )
        return _EstimatorAdapter(name, seed, values, estimator)

    size = int(training_size or 0)
    early_stopping = size >= 20
    estimator = MLPRegressor(
        hidden_layer_sizes=tuple(values.get("hidden_layer_sizes", (64,))),
        activation=str(values.get("activation", "relu")),
        alpha=float(values.get("alpha", 1e-4)),
        early_stopping=early_stopping,
        validation_fraction=0.1,
        n_iter_no_change=30,
        max_iter=int(values.get("max_iter", 2000)),
        random_state=int(seed),
        solver="adam",
        learning_rate_init=1e-3,
    )
    return _MLPAdapter(seed, values, estimator)


@dataclass(slots=True)
class TrainOnlyPreprocessor:
    """Median imputation, inactive-feature removal and standardization fitted on train only."""

    missing: str = "median"
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 1e-8
    imputer: SimpleImputer | None = field(default=None, init=False)
    scaler: StandardScaler | None = field(default=None, init=False)
    feature_names: tuple[str, ...] = field(default=(), init=False)
    active_names: tuple[str, ...] = field(default=(), init=False)
    active_mask: np.ndarray | None = field(default=None, init=False)
    fit_ids: tuple[str, ...] = field(default=(), init=False)
    metadata: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.missing not in {"median", "raise"}:
            raise ValueError("missing must be median or raise")

    @staticmethod
    def _numeric(frame: pd.DataFrame) -> np.ndarray:
        values = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError("feature matrix contains infinite values")
        return values

    def fit(self, frame: pd.DataFrame) -> "TrainOnlyPreprocessor":
        if not self.feature_names and frame.shape[1] > 0:
            self.feature_names = tuple(map(str, frame.columns))
        elif self.scaler is not None:
            raise RuntimeError("TrainOnlyPreprocessor instances may only be fitted once")
        if frame.empty or not self.feature_names:
            raise ValueError("training feature matrix must be non-empty")
        self.fit_ids = tuple(map(str, frame.index))
        values = self._numeric(frame.loc[:, self.feature_names])
        if self.missing == "raise" and np.isnan(values).any():
            raise ValueError("training features contain missing values")
        if self.missing == "median":
            self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            values = np.asarray(self.imputer.fit_transform(values), dtype=float)
        standard_deviation = np.std(values, axis=0)
        positive = standard_deviation[standard_deviation > 0]
        reference = float(np.median(positive)) if positive.size else 0.0
        floor = max(self.variance_floor_abs, self.variance_floor_rel * reference)
        self.active_mask = standard_deviation > floor
        if not self.active_mask.any():
            raise ValueError("all training features are constant or below the variance floor")
        self.active_names = tuple(
            name
            for name, active in zip(self.feature_names, self.active_mask, strict=True)
            if active
        )
        self.scaler = StandardScaler().fit(values[:, self.active_mask])
        self.metadata = {
            "fit_scope": "train_only",
            "fit_ids_hash": ids_hash(self.fit_ids),
            "fit_size": len(self.fit_ids),
            "feature_count_input": len(self.feature_names),
            "feature_count_active": len(self.active_names),
            "active_features": list(self.active_names),
            "inactive_features": [
                name
                for name, active in zip(self.feature_names, self.active_mask, strict=True)
                if not active
            ],
            "variance_floor_effective": floor,
            "missing": self.missing,
        }
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.scaler is None or self.active_mask is None:
            raise RuntimeError("preprocessor must be fitted before transform")
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f"feature frame is missing columns: {missing}")
        if frame.empty:
            return pd.DataFrame(index=frame.index.copy(), columns=self.active_names, dtype=float)
        values = self._numeric(frame.loc[:, self.feature_names])
        if self.missing == "raise" and np.isnan(values).any():
            raise ValueError("feature matrix contains missing values")
        if self.imputer is not None:
            values = np.asarray(self.imputer.transform(values), dtype=float)
        transformed = self.scaler.transform(values[:, self.active_mask])
        if not np.isfinite(transformed).all():
            raise ValueError("preprocessing left non-finite values")
        return pd.DataFrame(transformed, index=frame.index.copy(), columns=self.active_names)

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)
