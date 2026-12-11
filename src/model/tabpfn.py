"""TabPFN 2.5 API and local TabPFN regression adapters."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .base import Prediction, RegressionModel


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)
    else:
        load_dotenv(override=False)


class TabPFNRegressor(RegressionModel):
    """Preserve the source project's explicit v2.5 API choice; require opt-in."""

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        super().__init__(name, parameters, seed)
        self.feature_mode = self.parameters.get("feature_mode", "numeric")
        self.text_columns = self.parameters.get("text_columns", [])
        self.standardize = self.parameters.get("standardize", False)
        if self.feature_mode not in ("numeric", "text") or not isinstance(self.standardize, bool):
            raise ValueError("TabPFN requires feature_mode numeric or text and boolean standardize")
        if (not isinstance(self.text_columns, list)
                or any(not isinstance(col, str) or not col.strip() for col in self.text_columns)
                or len(set(self.text_columns)) != len(self.text_columns)
                or (self.feature_mode == "text") != bool(self.text_columns)):
            raise ValueError("TabPFN text mode requires explicit, unique text_columns")
        self.numeric = self.feature_mode == "numeric"

    def _api_features(self, x: pd.DataFrame, *, fitting: bool = False):
        # Preserve strings and numeric dtypes separately for the API's text support.
        if self.numeric and not self.standardize:
            return self._inputs(x, fitting=fitting)
        self._inputs(x, fitting=fitting)
        if set(self.text_columns) - set(x.columns):
            raise ValueError("TabPFN input is missing configured text columns")
        features = x.copy()
        numeric = [col for col in features if col not in self.text_columns]
        if not numeric or any(
            not features[col].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
            for col in self.text_columns
        ):
            raise ValueError("TabPFN Text requires numeric features and nonempty processing strings")
        values = features[numeric].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("TabPFN numeric columns must contain finite numbers")
        if self.standardize and numeric:
            if fitting:
                self.scaler = StandardScaler().fit(values)
            values = self.scaler.transform(values)
        if self.numeric:
            return values
        for column in self.text_columns:
            features[column] = features[column].astype(object)
        for index, column in enumerate(numeric):
            features[column] = values[:, index]
        return features

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> TabPFNRegressor:
        if self.parameters.get("allow_remote") is not True or set(self.parameters) - {
            "allow_remote", "feature_mode", "text_columns", "standardize",
        }:
            raise ValueError("TabPFN API requires allow_remote: true and recognized parameters")
        self._training(x, y, sample_ids)
        values = self._api_features(x, fitting=True)
        _load_dotenv_if_available()
        try:
            from tabpfn_client import TabPFNRegressor as ApiRegressor
            from tabpfn_client import set_access_token
            from tabpfn_client.constants import ModelVersion
        except ImportError as error:
            raise ImportError(
                "Install the models-tabpfn extra to enable the TabPFN API adapter"
            ) from error
        token = os.getenv("TABPFN_API_KEY") or os.getenv("PRIORLABS_API_KEY")
        if not token:
            raise ValueError(
                "Set TABPFN_API_KEY or PRIORLABS_API_KEY to use the explicit API backend"
            )
        set_access_token(token)
        self.estimator = ApiRegressor.create_default_for_version(
            ModelVersion.V2_5, random_state=self.seed
        )
        if str(getattr(self.estimator, "model_path", "")) != "v2.5_default":
            raise ValueError("TabPFN did not resolve the requested v2.5_default model")
        self.estimator.fit(values, np.asarray(y, dtype=float))
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        values = self._api_features(x)
        mean = np.asarray(self.estimator.predict(values, output_type="mean"), dtype=float).reshape(-1)
        quantiles = self.estimator.predict(values, output_type="quantiles", quantiles=[0.16, 0.84])
        if isinstance(quantiles, np.ndarray) and quantiles.shape != (2, len(x)):
            raise ValueError("TabPFN quantile array must have shape (2, n_candidates)")
        if not isinstance(quantiles, (list, tuple, np.ndarray)) or len(quantiles) != 2:
            raise ValueError("Expected two TabPFN quantile vectors (0.16, 0.84)")
        lower, upper = (np.asarray(q, dtype=float).reshape(-1) for q in quantiles)
        if mean.shape != (len(x),) or lower.shape != mean.shape or upper.shape != mean.shape:
            raise ValueError("TabPFN returned misaligned predictions")
        if not np.isfinite(lower).all() or not np.isfinite(upper).all() or (upper < lower).any():
            raise ValueError("TabPFN returned invalid or misaligned quantiles")
        return Prediction(mean, (upper - lower) / 2, "half_central_68_percent_interval")


class TabPFNNumericRegressor(TabPFNRegressor):
    """TabPFN Numeric mode over numeric composition and process features."""

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        configured = {"feature_mode": "numeric", **parameters}
        if configured["feature_mode"] != "numeric":
            raise ValueError("TabPFN Numeric mode cannot be configured as text mode")
        super().__init__(name, configured, seed)


class TabPFNTextRegressor(TabPFNRegressor):
    """TabPFN Text mode with explicit processing-text columns."""

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        configured = {"feature_mode": "text", **parameters}
        if configured["feature_mode"] != "text":
            raise ValueError("TabPFN Text mode cannot be configured as numeric mode")
        super().__init__(name, configured, seed)


class TabPFNLocalRegressor(RegressionModel):
    """Local TabPFN adapter supporting automatic weight download from HuggingFace."""

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        super().__init__(name, parameters, seed)
        self.standardize = bool(parameters.get("standardize", False))
        self.device = str(parameters.get("device", "auto"))
        self.n_estimators = int(parameters.get("n_estimators", 8))
        self.model_path = parameters.get("model_path", "auto")
        self.ignore_pretraining_limits = bool(parameters.get("ignore_pretraining_limits", True))
        self.scaler: StandardScaler | None = None
        self.estimator: Any = None

    def _resolve_local_model_path(self) -> Any:
        if self.model_path in (None, "", "auto"):
            try:
                from tabpfn.model_loading import get_cache_dir
                v2_6_ckpt = Path(get_cache_dir()) / "tabpfn-v2.6-regressor-v2.6_default.ckpt"
                if v2_6_ckpt.is_file():
                    return v2_6_ckpt
            except Exception:
                pass
            return "auto"
        if str(self.model_path).lower() in ("v2.6", "2.6", "latest"):
            try:
                from tabpfn.model_loading import get_cache_dir
                v2_6_ckpt = Path(get_cache_dir()) / "tabpfn-v2.6-regressor-v2.6_default.ckpt"
                if v2_6_ckpt.is_file():
                    return v2_6_ckpt
            except Exception:
                pass
        p = Path(self.model_path)
        if p.is_file():
            return p
        try:
            from tabpfn.model_loading import get_cache_dir
            cached = Path(get_cache_dir()) / self.model_path
            if cached.is_file():
                return cached
        except Exception:
            pass
        return self.model_path

    def _transform_features(self, x: pd.DataFrame, *, fitting: bool = False) -> np.ndarray:
        values = self._inputs(x, fitting=fitting)
        if not self.standardize:
            return values
        if fitting:
            self.scaler = StandardScaler().fit(values)
        return self.scaler.transform(values)

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> TabPFNLocalRegressor:
        self._training(x, y, sample_ids)
        values = self._transform_features(x, fitting=True)
        _load_dotenv_if_available()
        try:
            from tabpfn import TabPFNRegressor as LocalRegressor
        except ImportError as error:
            raise ImportError(
                "Install the local 'tabpfn' package to enable tabpfn_local"
            ) from error
        resolved_path = self._resolve_local_model_path()
        kwargs: dict[str, Any] = {
            "device": self.device,
            "n_estimators": self.n_estimators,
            "random_state": self.seed,
            "ignore_pretraining_limits": self.ignore_pretraining_limits,
        }
        if resolved_path not in (None, "", "auto"):
            kwargs["model_path"] = resolved_path
        self.estimator = LocalRegressor(**kwargs)
        self.estimator.fit(values, np.asarray(y, dtype=float))
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        if self.estimator is None:
            raise RuntimeError("TabPFNLocalRegressor must be fitted before prediction")
        values = self._transform_features(x)
        mean = np.asarray(self.estimator.predict(values, output_type="mean"), dtype=float).reshape(-1)
        try:
            quantiles = self.estimator.predict(
                values, output_type="quantiles", quantiles=[0.16, 0.84]
            )
        except (TypeError, ValueError):
            return Prediction(mean, None, "unavailable")
        if isinstance(quantiles, (list, tuple, np.ndarray)) and len(quantiles) == 2:
            lower, upper = (np.asarray(q, dtype=float).reshape(-1) for q in quantiles)
            if (
                lower.shape == mean.shape
                and upper.shape == mean.shape
                and np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and (upper >= lower).all()
            ):
                return Prediction(mean, (upper - lower) / 2, "half_central_68_percent_interval")
        return Prediction(mean, None, "unavailable")
