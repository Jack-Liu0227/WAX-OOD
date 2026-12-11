"""Validated model inputs, uncertainty semantics and portable local checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_SCHEMA_VERSION = 1


class UncertaintyUnavailableError(ValueError):
    """The fitted estimator supplies point predictions only."""


@dataclass(frozen=True)
class Prediction:
    mean: np.ndarray
    std: np.ndarray | None
    uncertainty_kind: str

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or not np.isfinite(self.mean).all():
            raise ValueError("Predictions must be a finite one-dimensional array")
        if self.std is not None:
            if self.std.shape != self.mean.shape or not np.isfinite(self.std).all():
                raise ValueError("Uncertainty must be finite and aligned with predictions")
            if (self.std < 0).any():
                raise ValueError("Uncertainty must not be negative")

    def require_std(self) -> np.ndarray:
        if self.std is None:
            raise UncertaintyUnavailableError(
                "This estimator has no declared predictive uncertainty; use a point-prediction "
                "policy or a model with an explicitly defined uncertainty estimator."
            )
        return self.std


class RegressionModel:
    """Shared metadata, input contracts and persistence for regression adapters."""

    numeric = True

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        self.name = name
        self.parameters = dict(parameters)
        self.seed = int(seed)
        self.feature_names: tuple[str, ...] = ()
        self.training_metadata: dict[str, Any] = {}

    def _inputs(self, x: pd.DataFrame, *, fitting: bool = False) -> np.ndarray:
        if not isinstance(x, pd.DataFrame) or not len(x) or x.columns.duplicated().any():
            raise ValueError("Model input must be a nonempty DataFrame with unique columns")
        if not all(isinstance(column, str) for column in x.columns):
            raise ValueError("Feature names must be strings")
        if not len(x.columns) or x.isna().any().any():
            raise ValueError("Model inputs must have features and no missing values")
        if not fitting and tuple(x.columns) != self.feature_names:
            raise ValueError("Prediction feature order differs from the fitted model")
        values = x.to_numpy(dtype=float) if self.numeric else x.to_numpy()
        if self.numeric and not np.isfinite(values).all():
            raise ValueError("Model features must be finite numeric values")
        return values

    def _training(self, x: pd.DataFrame, y: np.ndarray, sample_ids: list[str]) -> np.ndarray:
        if isinstance(y, pd.Series) and not y.index.equals(x.index):
            raise ValueError("Target and feature DataFrame indices are not aligned")
        values = self._inputs(x, fitting=True)
        targets = np.asarray(y, dtype=float)
        ids = [str(item) for item in sample_ids]
        if len(ids) != len(x) or len(set(ids)) != len(ids) or any(not i.strip() for i in ids):
            raise ValueError("Training sample IDs must be unique and aligned with feature rows")
        if targets.shape != (len(x),) or not np.isfinite(targets).all():
            raise ValueError("Training targets must be finite and aligned with feature rows")
        self.feature_names = tuple(x.columns)
        self.training_metadata = {
            "sample_ids": ids,
            "n_samples": len(x),
            "feature_names": list(self.feature_names),
            "feature_hash": hashlib.sha256(
                pd.util.hash_pandas_object(x, index=False).to_numpy().tobytes()
            ).hexdigest(),
            "target_hash": hashlib.sha256(targets.tobytes()).hexdigest(),
        }
        return values

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> RegressionModel:
        raise NotImplementedError

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        raise NotImplementedError

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.predict_distribution(x).mean

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "model": self.name,
            "parameters": self.parameters,
            "seed": self.seed,
            "training": self.training_metadata,
            "environment": {
                "python": platform.python_version(),
                **{name: version(name) for name in ("numpy", "scikit-learn", "joblib")},
            },
        }

    def save(self, path: str | Path) -> None:
        if not self.training_metadata:
            raise ValueError("Fit the model before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        joblib.dump({"schema_version": MODEL_SCHEMA_VERSION, "model": self}, temporary)
        os.replace(temporary, path)
        manifest = {
            **self.metadata(),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        metadata_path = path.with_suffix(".json")
        temporary = metadata_path.with_name(metadata_path.name + ".tmp")
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, metadata_path)


def load_model(path: str | Path) -> RegressionModel:
    """Load a trusted checkpoint written by this module, verifying its manifest."""
    path = Path(path)
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint hash does not match its manifest")
    payload = joblib.load(path)
    if payload.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("Unsupported model checkpoint schema")
    model = payload["model"]
    if not isinstance(model, RegressionModel):
        raise TypeError("Checkpoint does not contain a regression adapter")
    return model
